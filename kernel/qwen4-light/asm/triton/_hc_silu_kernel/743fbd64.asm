// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_silu_kernel/743fbd64.ptx
// PTX SHA-256 8e0f3d8289c31701bbaf71a83a0daae11c309e755d12c56869f30d7fc6fdcca0
// Resources are 12 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// Map CTA to one token and vector lanes to low-rank features. LDG reads the projection, MUFU.EX2 and reciprocal form SiLU after the compile-time 1/HC scale, and STG writes the transformed BF16 output.
//
// Source phases
//   L113  Read the per-token projection and scale by one quarter in FP32.
//   L114  Compute sigmoid with the exponential and reciprocal sequence.
//   L118  Round to the output type and write the projection for the next launch.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._hc_silu_kernel     --------------------------
	.section	.text._hc_silu_kernel,"ax",@progbits
	.align	128
        .global         _hc_silu_kernel
        .type           _hc_silu_kernel,@function
        .size           _hc_silu_kernel,(.L_x_1 - _hc_silu_kernel)
        .other          _hc_silu_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_hc_silu_kernel:
.text._hc_silu_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 95
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 106
        /*0010*/                   S2UR UR6, SR_CTAID.X ;
        /*0020*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 107
        /*0030*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 111
        /*0040*/                   ACQBULK ;
	// Read the per-token projection and scale by one quarter in FP32.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 113
        /*0050*/                   LDCU.64 UR10, c[0x0][0x380] ;
        /*0060*/                   LDCU.64 UR12, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 106
        /*0070*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 113
        /*0080*/                   UIMAD.WIDE.U32 UR4, UR6, UR8, URZ ;
        /*0090*/                   UIMAD UR8, UR7, UR6, URZ ;
        /*00a0*/                   ULEA UR7, UP0, UR4, UR10, 0x1 ;
        /*00b0*/                   UIADD3 UR5, UPT, UPT, UR5, UR8, URZ ;
        /*00c0*/                   ULEA.HI.X UR4, UR4, UR11, UR5, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 107
        /*00d0*/                   SHF.L.U32 R0, R0, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 113
        /*00e0*/                   MOV R2, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 107
        /*00f0*/                   LOP3.LUT R5, R0, 0xfe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 113
        /*0100*/                   MOV R3, UR4 ;
        /*0110*/                   IMAD.WIDE.U32 R2, R5, 0x2, R2 ;
        /*0120*/                   LDG.E R2, desc[UR12][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 106
        /*0130*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 113
        /*0140*/                   PRMT R0, R2.reuse, 0x7632, R0 ;
        /*0150*/                   SHF.L.U32 R4, R2, 0x10, RZ ;
        /*0160*/                   SHF.L.U32 R0, R0, 0x10, RZ ;
        /*0170*/                   FMUL R4, R4, 0.25 ;
        /*0180*/                   FMUL R0, R0, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0190*/                   FMUL R6, R4, -1.4426950216293334961 ;
        /*01a0*/                   FMUL R7, R0, -1.4426950216293334961 ;
        /*01b0*/                   FSETP.GEU.AND P0, PT, R6, -126, PT ;
        /*01c0*/                   FSETP.GEU.AND P1, PT, R7, -126, PT ;
        /*01d0*/              @!P0 FMUL R6, R6, 0.5 ;
        /*01e0*/              @!P1 FMUL R7, R7, 0.5 ;
        /*01f0*/                   MUFU.EX2 R2, R6 ;
        /*0200*/                   MUFU.EX2 R3, R7 ;
        /*0210*/                   HFMA2 R6, -RZ, RZ, 1.625, 0 ;
        /*0220*/              @!P0 FMUL R2, R2, R2 ;
        /*0230*/              @!P1 FMUL R3, R3, R3 ;
        /*0240*/                   FADD R2, R2, 1 ;
        /*0250*/                   FADD R3, R3, 1 ;
        /*0260*/                   FSETP.GT.AND P0, PT, R2, 8.50705917302346158658e+37, PT ;
        /*0270*/                   FSETP.GT.AND P1, PT, R3, 8.50705917302346158658e+37, PT ;
        /*0280*/                   FSEL R7, R6.reuse, 1, P0 ;
        /*0290*/                   FSEL R6, R6, 1, P1 ;
        /*02a0*/               @P0 FMUL R2, R2, 0.25 ;
        /*02b0*/               @P1 FMUL R3, R3, 0.25 ;
        /*02c0*/                   MUFU.RCP R2, R2 ;
        /*02d0*/                   MUFU.RCP R3, R3 ;
        /*02e0*/                   FMUL R7, R2, R7 ;
	// Compute sigmoid with the exponential and reciprocal sequence.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 114
        /*02f0*/                   FMUL R7, R4, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0300*/                   FMUL R9, R3, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 114
        /*0310*/                   FMUL R0, R0, R9 ;
	// Round to the output type and write the projection for the next launch.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 118
        /*0320*/                   LDCU.64 UR10, c[0x0][0x388] ;
        /*0330*/                   F2FP.BF16.F32.PACK_AB R7, R0, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 117
        /*0340*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 118
        /*0350*/                   UIMAD.WIDE.U32 UR4, UR6, UR9, URZ ;
        /*0360*/                   UIMAD UR6, UR7, UR6, URZ ;
        /*0370*/                   UIADD3 UR6, UPT, UPT, UR5, UR6, URZ ;
        /*0380*/                   ULEA UR5, UP0, UR4, UR10, 0x1 ;
        /*0390*/                   ULEA.HI.X UR4, UR4, UR11, UR6, 0x1, UP0 ;
        /*03a0*/                   MOV R2, UR5 ;
        /*03b0*/                   MOV R3, UR4 ;
        /*03c0*/                   IMAD.WIDE.U32 R2, R5, 0x2, R2 ;
        /*03d0*/                   STG.E desc[UR12][R2.64], R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 95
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
