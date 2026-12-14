// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_gate_mix_kernel/7443d9cd.ptx
// PTX SHA-256 36bdb561f520ab6bbb161517d725eaa441df7edf4fe5c86990fe9c37eee1b7d2
// Resources are 38 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// Map CTA to a token and a 512-feature tile. Four unrolled LDG pairs read activation and gate streams. MUFU.EX2 and reciprocal plus FMA compute sigmoid-weighted contributions. Scale by 1/HC and store once per feature. The mixer is a separate launch after the upstream GEMM.
//
// Source phases
//   L155  Each CTA handles one 512-feature tile for a token.
//   L166  Read one stream of gates and activations at a time.
//   L168  Unroll four sigmoid/multiply-accumulate steps in stream order.
//   L173  Write the averaged BF16 tile.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._hc_gate_mix_kernel --------------------------
	.section	.text._hc_gate_mix_kernel,"ax",@progbits
	.align	128
        .global         _hc_gate_mix_kernel
        .type           _hc_gate_mix_kernel,@function
        .size           _hc_gate_mix_kernel,(.L_x_1 - _hc_gate_mix_kernel)
        .other          _hc_gate_mix_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_hc_gate_mix_kernel:
.text._hc_gate_mix_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 139
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	// Each CTA handles one 512-feature tile for a token.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 153
        /*0020*/                   S2UR UR6, SR_CTAID.X ;
        /*0030*/                   LDCU.64 UR10, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*0040*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 154
        /*0050*/                   S2R R5, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 159
        /*0060*/                   ACQBULK ;
	// Read one stream of gates and activations at a time.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 166
        /*0070*/                   LDCU.64 UR12, c[0x0][0x388] ;
        /*0080*/                   LDCU.64 UR14, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*0090*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 166
        /*00a0*/                   UIMAD.WIDE.U32 UR4, UR6, UR11, URZ ;
        /*00b0*/                   UIMAD UR8, UR7, UR6, URZ ;
        /*00c0*/                   ULEA UR7, UP0, UR4, UR12, 0x1 ;
        /*00d0*/                   UIADD3 UR5, UPT, UPT, UR5, UR8, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*00e0*/                   SHF.L.U32 R0, R0, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 166
        /*00f0*/                   ULEA.HI.X UR4, UR4, UR13, UR5, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*0100*/                   LOP3.LUT R0, R0, 0x1fc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*0110*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 156
        /*0120*/                   ISETP.GE.U32.AND P0, PT, R5.reuse, 0x4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*0130*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 166
        /*0140*/                   MOV R6, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*0150*/                   CS2R R2, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 166
        /*0160*/                   MOV R7, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*0170*/                   LDCU.64 UR12, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*0180*/                   LEA R5, R5, R0, 0x9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 166
        /*0190*/                   IMAD.WIDE.U32 R6, R5, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*01a0*/              @!P0 LDG.E.64 R20, desc[UR14][R6.64] ;
        /*01b0*/              @!P0 LDG.E.64 R14, desc[UR14][R6.64+0x2000] ;
        /*01c0*/              @!P0 LDG.E.64 R16, desc[UR14][R6.64+0x1000] ;
        /*01d0*/              @!P0 LDG.E.64 R2, desc[UR14][R6.64+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 153
        /*01e0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*01f0*/                   UIMAD.WIDE.U32 UR4, UR6, UR10, URZ ;
        /*0200*/                   UIMAD UR8, UR7, UR6, URZ ;
        /*0210*/                   ULEA UR7, UP0, UR4, UR12, 0x1 ;
        /*0220*/                   UIADD3 UR5, UPT, UPT, UR5, UR8, URZ ;
        /*0230*/                   ULEA.HI.X UR4, UR4, UR13, UR5, 0x1, UP0 ;
        /*0240*/                   MOV R18, UR7 ;
	// Unroll four sigmoid/multiply-accumulate steps in stream order.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0250*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 167
        /*0260*/                   MOV R19, UR4 ;
        /*0270*/                   IMAD.WIDE.U32 R18, R5, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0280*/                   CS2R R12, SRZ ;
        /*0290*/                   CS2R R8, SRZ ;
        /*02a0*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*02b0*/                   LDCU UR4, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*02c0*/              @!P0 LDG.E.64 R10, desc[UR14][R18.64] ;
        /*02d0*/              @!P0 LDG.E.64 R12, desc[UR14][R18.64+0x1000] ;
        /*02e0*/              @!P0 LDG.E.64 R8, desc[UR14][R18.64+0x2000] ;
        /*02f0*/              @!P0 LDG.E.64 R6, desc[UR14][R18.64+0x3000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0300*/                   HFMA2 R18, -RZ, RZ, 1.625, 0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 155
        /*0310*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0320*/                   SHF.L.U32 R0, R20, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0330*/                   FMUL R35, R0, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0340*/                   PRMT R0, R14.reuse, 0x7632, R0 ;
        /*0350*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0360*/                   FSETP.GEU.AND P1, PT, R35, -126, PT ;
        /*0370*/                   FMUL R23, R14, -1.4426950216293334961 ;
        /*0380*/                   FSETP.GEU.AND P4, PT, R23, -126, PT ;
        /*0390*/              @!P1 FMUL R35, R35, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*03a0*/                   SHF.L.U32 R4, R16, 0x10, RZ ;
        /*03b0*/                   PRMT R20, R20, 0x7632, R20 ;
        /*03c0*/                   PRMT R22, R16, 0x7632, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*03d0*/                   MUFU.EX2 R35, R35 ;
        /*03e0*/                   FMUL R16, R4, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*03f0*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0400*/              @!P4 FMUL R23, R23, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0410*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
        /*0420*/                   PRMT R29, R17.reuse, 0x7632, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0430*/                   FMUL R25, R20, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0440*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0450*/                   FMUL R20, R22, -1.4426950216293334961 ;
        /*0460*/                   FSETP.GEU.AND P3, PT, R16, -126, PT ;
        /*0470*/                   MUFU.EX2 R23, R23 ;
        /*0480*/                   FMUL R14, R17, -1.4426950216293334961 ;
        /*0490*/              @!P1 FMUL R35, R35, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*04a0*/                   SHF.L.U32 R17, R0, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*04b0*/                   FSETP.GEU.AND P1, PT, R20, -126, PT ;
        /*04c0*/                   FMUL R22, R17, -1.4426950216293334961 ;
        /*04d0*/              @!P3 FMUL R16, R16, 0.5 ;
        /*04e0*/              @!P4 FMUL R23, R23, R23 ;
        /*04f0*/                   FSETP.GEU.AND P4, PT, R22, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0500*/                   PRMT R30, R21.reuse, 0x7632, R30 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0510*/                   MUFU.EX2 R16, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0520*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0530*/              @!P1 FMUL R20, R20, 0.5 ;
        /*0540*/                   FSETP.GEU.AND P2, PT, R25, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0550*/                   PRMT R19, R2, 0x7632, R19 ;
        /*0560*/                   SHF.L.U32 R28, R2, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0570*/                   FMUL R2, R21, -1.4426950216293334961 ;
        /*0580*/                   MUFU.EX2 R20, R20 ;
        /*0590*/              @!P4 FMUL R22, R22, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*05a0*/                   SHF.L.U32 R30, R30, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*05b0*/                   FSETP.GEU.AND P5, PT, R2, -126, PT ;
        /*05c0*/              @!P3 FMUL R16, R16, R16 ;
        /*05d0*/              @!P2 FMUL R25, R25, 0.5 ;
        /*05e0*/                   FSETP.GEU.AND P3, PT, R14, -126, PT ;
        /*05f0*/                   FADD R35, R35, 1 ;
        /*0600*/                   FMUL R30, R30, -1.4426950216293334961 ;
        /*0610*/                   MUFU.EX2 R22, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0620*/                   SHF.L.U32 R29, R29, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0630*/                   MUFU.EX2 R25, R25 ;
        /*0640*/              @!P1 FMUL R20, R20, R20 ;
        /*0650*/                   FSETP.GT.AND P6, PT, R35, 8.50705917302346158658e+37, PT ;
        /*0660*/              @!P5 FMUL R2, R2, 0.5 ;
        /*0670*/                   FSETP.GEU.AND P1, PT, R30, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0680*/                   SHF.L.U32 R26, R15, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0690*/                   FMUL R29, R29, -1.4426950216293334961 ;
        /*06a0*/              @!P3 FMUL R14, R14, 0.5 ;
        /*06b0*/                   MUFU.EX2 R2, R2 ;
        /*06c0*/                   FMUL R26, R26, -1.4426950216293334961 ;
        /*06d0*/                   FADD R24, R16, 1 ;
        /*06e0*/              @!P4 FMUL R22, R22, R22 ;
        /*06f0*/                   FSETP.GEU.AND P4, PT, R29, -126, PT ;
        /*0700*/              @!P2 FMUL R25, R25, R25 ;
        /*0710*/                   FSETP.GEU.AND P2, PT, R26, -126, PT ;
        /*0720*/               @P6 FMUL R35, R35, 0.25 ;
        /*0730*/                   FSEL R0, R18, 1, P6 ;
        /*0740*/                   MUFU.EX2 R14, R14 ;
        /*0750*/              @!P1 FMUL R30, R30, 0.5 ;
        /*0760*/                   FSETP.GT.AND P6, PT, R24, 8.50705917302346158658e+37, PT ;
        /*0770*/                   FADD R32, R25, 1 ;
        /*0780*/              @!P5 FMUL R2, R2, R2 ;
        /*0790*/                   MUFU.EX2 R30, R30 ;
        /*07a0*/                   FSETP.GT.AND P5, PT, R32, 8.50705917302346158658e+37, PT ;
        /*07b0*/                   FADD R31, R23, 1 ;
        /*07c0*/                   FADD R25, R20, 1 ;
        /*07d0*/              @!P4 FMUL R29, R29, 0.5 ;
        /*07e0*/              @!P2 FMUL R26, R26, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*07f0*/                   PRMT R4, R15, 0x7632, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0800*/              @!P3 FMUL R14, R14, R14 ;
        /*0810*/               @P6 FMUL R24, R24, 0.25 ;
        /*0820*/                   FSEL R17, R18, 1, P6 ;
        /*0830*/                   MUFU.EX2 R27, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0840*/                   PRMT R15, R3, 0x7632, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0850*/                   FSETP.GT.AND P6, PT, R31, 8.50705917302346158658e+37, PT ;
        /*0860*/                   FSETP.GT.AND P3, PT, R25, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0870*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0880*/                   FADD R23, R14, 1 ;
        /*0890*/                   MUFU.EX2 R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*08a0*/                   SHF.L.U32 R21, R4, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*08b0*/              @!P1 FMUL R30, R30, R30 ;
        /*08c0*/                   FMUL R4, R3, -1.4426950216293334961 ;
        /*08d0*/               @P5 FMUL R32, R32, 0.25 ;
        /*08e0*/                   FSEL R3, R18, 1, P5 ;
        /*08f0*/                   FMUL R28, R28, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0900*/                   SHF.L.U32 R19, R19, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0910*/                   FADD R33, R2, 1 ;
        /*0920*/                   FSETP.GT.AND P5, PT, R23, 8.50705917302346158658e+37, PT ;
        /*0930*/                   FADD R30, R30, 1 ;
        /*0940*/               @P6 FMUL R31, R31, 0.25 ;
        /*0950*/                   FSEL R16, R18.reuse, 1, P6 ;
        /*0960*/               @P3 FMUL R25, R25, 0.25 ;
        /*0970*/                   FSEL R14, R18, 1, P3 ;
        /*0980*/                   FMUL R19, R19, -1.4426950216293334961 ;
        /*0990*/              @!P4 FMUL R27, R27, R27 ;
        /*09a0*/                   FSETP.GT.AND P6, PT, R33, 8.50705917302346158658e+37, PT ;
        /*09b0*/                   FSETP.GEU.AND P3, PT, R28, -126, PT ;
        /*09c0*/                   FSETP.GT.AND P4, PT, R30, 8.50705917302346158658e+37, PT ;
        /*09d0*/                   FMUL R21, R21, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*09e0*/                   SHF.L.U32 R15, R15, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*09f0*/              @!P2 FMUL R26, R26, R26 ;
        /*0a00*/                   FSETP.GEU.AND P2, PT, R19, -126, PT ;
        /*0a10*/               @P5 FMUL R23, R23, 0.25 ;
        /*0a20*/                   FSEL R20, R18.reuse, 1, P5 ;
        /*0a30*/                   FMUL R15, R15, -1.4426950216293334961 ;
        /*0a40*/                   FSETP.GEU.AND P5, PT, R21, -126, PT ;
        /*0a50*/                   FADD R27, R27, 1 ;
        /*0a60*/               @P6 FMUL R33, R33, 0.25 ;
        /*0a70*/                   FSEL R2, R18, 1, P6 ;
        /*0a80*/              @!P3 FMUL R28, R28, 0.5 ;
        /*0a90*/                   FSETP.GEU.AND P1, PT, R15, -126, PT ;
        /*0aa0*/               @P4 FMUL R30, R30, 0.25 ;
        /*0ab0*/                   FSEL R29, R18, 1, P4 ;
        /*0ac0*/                   FSETP.GEU.AND P6, PT, R4.reuse, -126, PT ;
        /*0ad0*/                   FSETP.GT.AND P4, PT, R27, 8.50705917302346158658e+37, PT ;
        /*0ae0*/              @!P2 FMUL R19, R19, 0.5 ;
        /*0af0*/                   MUFU.RCP R23, R23 ;
        /*0b00*/              @!P5 FMUL R21, R21, 0.5 ;
        /*0b10*/                   MUFU.EX2 R28, R28 ;
        /*0b20*/              @!P1 FMUL R15, R15, 0.5 ;
        /*0b30*/                   MUFU.EX2 R19, R19 ;
        /*0b40*/              @!P6 FMUL R4, R4, 0.5 ;
        /*0b50*/               @P4 FMUL R27, R27, 0.25 ;
        /*0b60*/                   MUFU.EX2 R21, R21 ;
        /*0b70*/                   FADD R26, R26, 1 ;
        /*0b80*/                   MUFU.RCP R24, R24 ;
        /*0b90*/              @!P3 FMUL R28, R28, R28 ;
        /*0ba0*/                   MUFU.RCP R25, R25 ;
        /*0bb0*/                   FSETP.GT.AND P3, PT, R26, 8.50705917302346158658e+37, PT ;
        /*0bc0*/                   FMUL R20, R23, R20 ;
        /*0bd0*/                   MUFU.EX2 R15, R15 ;
        /*0be0*/                   MUFU.RCP R35, R35 ;
        /*0bf0*/                   FADD R23, R22, 1 ;
        /*0c00*/              @!P2 FMUL R19, R19, R19 ;
        /*0c10*/                   MUFU.RCP R32, R32 ;
        /*0c20*/                   MUFU.EX2 R4, R4 ;
        /*0c30*/                   MUFU.RCP R27, R27 ;
        /*0c40*/              @!P5 FMUL R21, R21, R21 ;
        /*0c50*/                   FADD R19, R19, 1 ;
        /*0c60*/                   FSETP.GT.AND P5, PT, R23, 8.50705917302346158658e+37, PT ;
        /*0c70*/                   MUFU.RCP R33, R33 ;
        /*0c80*/                   MUFU.RCP R30, R30 ;
        /*0c90*/                   FMUL R17, R24, R17 ;
        /*0ca0*/                   FMUL R14, R25, R14 ;
        /*0cb0*/              @!P1 FMUL R15, R15, R15 ;
        /*0cc0*/                   FSEL R24, R18, 1, P4 ;
        /*0cd0*/              @!P6 FMUL R4, R4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0ce0*/                   SHF.L.U32 R25, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0cf0*/               @P3 FMUL R26, R26, 0.25 ;
        /*0d00*/                   FSETP.GT.AND P1, PT, R19, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0d10*/                   PRMT R10, R10, 0x7632, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0d20*/                   FMUL R0, R35, R0 ;
        /*0d30*/                   FADD R21, R21, 1 ;
        /*0d40*/                   FMUL R3, R32, R3 ;
        /*0d50*/                   FADD R28, R28, 1 ;
        /*0d60*/                   FADD R32, R4, 1 ;
        /*0d70*/                   FMUL R27, R27, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0d80*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0d90*/                   FADD R15, R15, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0da0*/                   PRMT R24, R11, 0x7632, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0db0*/                   MUFU.RCP R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0dc0*/                   FFMA R22, R0, R25, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0dd0*/                   FSETP.GT.AND P2, PT, R21, 8.50705917302346158658e+37, PT ;
        /*0de0*/                   FMUL R2, R33, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0df0*/                   SHF.L.U32 R25, R11, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0e00*/                   FMUL R4, R30, R29 ;
        /*0e10*/               @P5 FMUL R23, R23, 0.25 ;
        /*0e20*/                   FSEL R11, R18, 1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0e30*/                   FFMA R29, R3, R10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0e40*/                   FSETP.GT.AND P6, PT, R28, 8.50705917302346158658e+37, PT ;
        /*0e50*/                   FSETP.GT.AND P4, PT, R32, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0e60*/                   SHF.L.U32 R33, R24, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0e70*/                   FSETP.GT.AND P3, PT, R15, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0e80*/                   PRMT R3, R12, 0x7632, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0e90*/                   MUFU.RCP R0, R23 ;
        /*0ea0*/               @P1 FMUL R19, R19, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0eb0*/                   FFMA R24, R4, R33, RZ ;
        /*0ec0*/                   SHF.L.U32 R4, R3, 0x10, RZ ;
        /*0ed0*/                   PRMT R10, R13.reuse, 0x7632, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0ee0*/                   MUFU.RCP R3, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0ef0*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
        /*0f00*/                   FFMA R25, R2, R25, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0f10*/               @P2 FMUL R21, R21, 0.25 ;
        /*0f20*/               @P6 FMUL R28, R28, 0.25 ;
        /*0f30*/                   MUFU.RCP R31, R31 ;
        /*0f40*/               @P4 FMUL R32, R32, 0.25 ;
        /*0f50*/               @P3 FMUL R15, R15, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0f60*/                   FFMA R20, R20, R13, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0f70*/                   FMUL R13, R26, R11 ;
        /*0f80*/                   FSEL R11, R18, 1, P5 ;
        /*0f90*/                   MUFU.RCP R2, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0fa0*/                   FFMA R14, R14, R4, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0fb0*/                   FSEL R4, R18, 1, P1 ;
        /*0fc0*/                   FMUL R11, R0, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0fd0*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0fe0*/                   MUFU.RCP R28, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*0ff0*/                   PRMT R0, R8.reuse, 0x7632, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1000*/                   FMUL R3, R3, R4 ;
        /*1010*/                   MUFU.RCP R32, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1020*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1030*/                   MUFU.RCP R15, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1040*/                   SHF.L.U32 R4, R9, 0x10, RZ ;
        /*1050*/                   FFMA R17, R17, R12, R22 ;
        /*1060*/                   SHF.L.U32 R0, R0, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1070*/                   FMUL R16, R31, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1080*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1090*/                   FSEL R19, R18, 1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*10a0*/                   PRMT R9, R9, 0x7632, R9 ;
        /*10b0*/                   FFMA R17, R16, R8, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*10c0*/                   FSEL R21, R18.reuse, 1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*10d0*/                   FFMA R13, R13, R4, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*10e0*/                   FSEL R23, R18.reuse, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*10f0*/                   FFMA R14, R11, R0, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1100*/                   FSEL R18, R18, 1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1110*/                   FFMA R27, R27, R10, R24 ;
        /*1120*/                   PRMT R0, R6, 0x7632, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1130*/                   FMUL R2, R2, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1140*/                   SHF.L.U32 R8, R9, 0x10, RZ ;
        /*1150*/                   PRMT R4, R7.reuse, 0x7632, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1160*/                   FMUL R28, R28, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1170*/                   SHF.L.U32 R9, R6, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1180*/                   FMUL R32, R32, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*1190*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*11a0*/                   FMUL R15, R15, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 168
        /*11b0*/                   SHF.L.U32 R0, R0, 0x10, RZ ;
        /*11c0*/                   FFMA R2, R2, R8, R27 ;
        /*11d0*/                   SHF.L.U32 R4, R4, 0x10, RZ ;
        /*11e0*/                   FFMA R9, R28, R9, R17 ;
        /*11f0*/                   FFMA R7, R32, R7, R13 ;
        /*1200*/                   FFMA R0, R3, R0, R14 ;
        /*1210*/                   FFMA R2, R15, R4, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 169
        /*1220*/                   FMUL R9, R9, 0.25 ;
        /*1230*/                   FMUL R7, R7, 0.25 ;
        /*1240*/                   FMUL R0, R0, 0.25 ;
        /*1250*/                   FMUL R4, R2, 0.25 ;
	// Write the averaged BF16 tile.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 173
        /*1260*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 172
        /*1270*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 173
        /*1280*/                   F2FP.BF16.F32.PACK_AB R6, R0, R9 ;
        /*1290*/                   UIMAD.WIDE.U32 UR4, UR6, UR4, URZ ;
        /*12a0*/                   F2FP.BF16.F32.PACK_AB R7, R4, R7 ;
        /*12b0*/                   UIMAD UR6, UR7, UR6, URZ ;
        /*12c0*/                   UIADD3 UR6, UPT, UPT, UR5, UR6, URZ ;
        /*12d0*/                   ULEA UR5, UP0, UR4, UR8, 0x1 ;
        /*12e0*/                   ULEA.HI.X UR4, UR4, UR9, UR6, 0x1, UP0 ;
        /*12f0*/                   MOV R2, UR5 ;
        /*1300*/                   MOV R3, UR4 ;
        /*1310*/                   IMAD.WIDE.U32 R2, R5, 0x2, R2 ;
        /*1320*/               @P0 EXIT ;
        /*1330*/                   STG.E.64 desc[UR14][R2.64], R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 139
        /*1340*/                   EXIT ;
.L_x_0:
        /*1350*/                   BRA `(.L_x_0);
        /*1360*/                   NOP;
        /*1370*/                   NOP;
        /*1380*/                   NOP;
        /*1390*/                   NOP;
        /*13a0*/                   NOP;
        /*13b0*/                   NOP;
        /*13c0*/                   NOP;
        /*13d0*/                   NOP;
        /*13e0*/                   NOP;
        /*13f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
