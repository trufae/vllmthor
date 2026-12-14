// Triton AOT example for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_store_qsa_rows_kernel/source-only.ptx
// PTX SHA-256 b54b9b3775696e4632e0157ec5697f188efcddcafa2579fcb608ce12c17962e8
// Resources are 16 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Copies one row per CTA to its paged cache slot. The unfused QSA path uses this for compressed K, raw ring K and optional positions.
//
// Source phases
//   L395  Read one slot for the row and mask out invalid or unassigned slots.
//   L399  Divide the slot into cache page and offset. A non-power-of-two page size needs extra integer address arithmetic.
//   L401  Load only live row elements, then scatter them to the destination selected by the page and offset.
//   L406  The wrapper uses four warps even for three-element position rows, which leaves almost all lanes without useful copy work.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._store_qsa_rows_kernel --------------------------
	.section	.text._store_qsa_rows_kernel,"ax",@progbits
	.align	128
        .global         _store_qsa_rows_kernel
        .type           _store_qsa_rows_kernel,@function
        .size           _store_qsa_rows_kernel,(.L_x_1 - _store_qsa_rows_kernel)
        .other          _store_qsa_rows_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_store_qsa_rows_kernel:
.text._store_qsa_rows_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 380
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	// Read one slot for the row and mask out invalid or unassigned slots.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 395
        /*0010*/                   S2UR UR8, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 397
        /*0020*/                   LDCU.64 UR4, c[0x0][0x388] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 398
        /*0040*/                   LDC R3, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 396
        /*0050*/                   LDCU.128 UR12, c[0x0][0x390] ;
        /*0060*/                   LDC.64 R6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 397
        /*0070*/                   ULEA UR4, UP0, UR8, UR4, 0x3 ;
        /*0080*/                   ULEA.HI.X UR5, UR8, UR5, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 398
        /*0090*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*00a0*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
        /*00b0*/                   LDG.E.64 R4, desc[UR6][R4.64] ;
        /*00c0*/                   IMAD R3, R3, 0x440, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 402
        /*00d0*/                   IMAD R0, R6, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 396
        /*00e0*/                   S2R R2, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 402
        /*00f0*/                   LEA R6, P1, R0, UR12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 396
        /*0100*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR14 ;
        /*0110*/                   SHF.L.U32 R2, R2, 0x1, RZ ;
        /*0120*/                   LOP3.LUT R2, R2, 0xfe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 398
        /*0130*/                   ISETP.GE.U32.AND P0, PT, R4.reuse, R3, PT ;
        /*0140*/                   SHF.R.S32.HI R3, RZ, 0x1f, R3 ;
        /*0150*/                   ISETP.GT.U32.AND P2, PT, R4, -0x1, PT ;
        /*0160*/                   ISETP.GE.AND.EX P0, PT, R5, R3, PT, P0 ;
        /*0170*/                   ISETP.GT.AND P0, PT, R7, UR8, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 402
        /*0180*/                   LEA.HI.X.SX32 R7, R0, UR13, 0x1, P1 ;
	// Load only live row elements, then scatter them to the destination selected by the page and offset.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 401
        /*0190*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
	// Divide the slot into cache page and offset. A non-power-of-two page size needs extra integer address arithmetic.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 399
        /*01a0*/                   ISETP.GT.U32.AND P1, PT, R4, RZ, PT ;
        /*01b0*/                   ISETP.GT.AND.EX P0, PT, R5.reuse, -0x1, P0, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 402
        /*01c0*/                   IMAD.WIDE.U32 R6, R2, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 399
        /*01d0*/                   ISETP.GT.AND.EX P1, PT, R5, RZ, PT, P1 ;
        /*01e0*/                   SEL R13, R5, RZ, P1 ;
        /*01f0*/                   SEL R12, R4, RZ, P1 ;
        /*0200*/                   IMAD.WIDE.U32 R8, R13, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 401
        /*0210*/               @P0 LDG.E R0, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 399
        /*0220*/                   IMAD.WIDE.U32 R4, R12, 0x78787879, RZ ;
        /*0230*/                   IMAD.WIDE.U32 R8, P1, R12, 0x78787878, R8 ;
        /*0240*/                   IMAD.X R11, RZ, RZ, RZ, P1 ;
        /*0250*/                   IADD3 RZ, P1, PT, R5, R8, RZ ;
        /*0260*/                   MOV R10, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 407
        /*0270*/                   LDC.64 R4, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 399
        /*0280*/                   IMAD.WIDE.U32.X R6, R13, 0x78787878, R10, P1 ;
        /*0290*/                   SHF.R.U64 R9, R6, 0x9, R7.reuse ;
        /*02a0*/                   SHF.R.U32.HI R3, RZ, 0x9, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 400
        /*02b0*/                   IMAD.WIDE.U32 R6, R9, -0x440, R12 ;
        /*02c0*/                   IMAD R8, R3.reuse, -0x440, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 408
        /*02d0*/                   IMAD R10, R3, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 400
        /*02e0*/                   IADD3 R3, PT, PT, R7, -R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 408
        /*02f0*/                   IMAD R7, R9.reuse, UR4, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 396
        /*0300*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 408
        /*0310*/                   IMAD.WIDE.U32 R8, R9, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 409
        /*0320*/                   IMAD R13, R3, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 407
        /*0330*/                   LEA R3, P1, R8, R4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 408
        /*0340*/                   IMAD.IADD R4, R9, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 409
        /*0350*/                   IMAD.WIDE.U32 R10, R6, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 407
        /*0360*/                   LEA.HI.X R5, R8, R5, R4, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 409
        /*0370*/                   IMAD R13, R6, UR4, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 407
        /*0380*/                   LEA R4, P1, R10, R3, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 409
        /*0390*/                   IADD3 R3, PT, PT, R11, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 407
        /*03a0*/                   LEA.HI.X R5, R10, R5, R3, 0x1, P1 ;
        /*03b0*/                   IMAD.WIDE.U32 R2, R2, 0x2, R4 ;
	// The wrapper uses four warps even for three-element position rows, which leaves almost all lanes without useful copy work.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 406
        /*03c0*/              @!P0 EXIT ;
        /*03d0*/                   STG.E desc[UR6][R2.64], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 380
        /*03e0*/                   EXIT ;
.L_x_0:
        /*03f0*/                   BRA `(.L_x_0);
        /*0400*/                   NOP;
        /*0410*/                   NOP;
        /*0420*/                   NOP;
        /*0430*/                   NOP;
        /*0440*/                   NOP;
        /*0450*/                   NOP;
        /*0460*/                   NOP;
        /*0470*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
