// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_combine_kernel/d686b8b8.ptx
// PTX SHA-256 f9a26a6663524445df62fdd13cfd6c1412f6c02cb4be5d339833edf193d865c1
// Resources are 31 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 2048 dynamic shared bytes/CTA at launch.
// Map CTA to a token and feature tile. Load routed block and residual. Optional scalar shared-expert and vector injection sigmoid branches feed the broadcast cross-stream combine. A shared exchange supports layout conversion before BF16 global stores.
//
// Source phases
//   L436  Read four injection gates and tile the routed result plus existing residual.
//   L443  Optionally apply the shared-expert sigmoid and add its output to the routed tile.
//   L450  Apply the per-stream gate, then add the residual.
//   L456  Store all stream results in one CTA tile.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._hc_combine_kernel  --------------------------
	.section	.text._hc_combine_kernel,"ax",@progbits
	.align	128
        .global         _hc_combine_kernel
        .type           _hc_combine_kernel,@function
        .size           _hc_combine_kernel,(.L_x_1 - _hc_combine_kernel)
        .other          _hc_combine_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_hc_combine_kernel:
.text._hc_combine_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 403
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 422
        /*0010*/                   S2UR UR8, SR_CTAID.X ;
	// Optionally apply the shared-expert sigmoid and add its output to the routed tile.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 443
        /*0020*/                   LDCU.64 UR4, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 433
        /*0030*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0040*/                   S2R R14, SR_TID.X ;
        /*0050*/                   LDCU.64 UR14, c[0x0][0x358] ;
	// Read four injection gates and tile the routed result plus existing residual.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 436
        /*0060*/                   LDCU.64 UR10, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 423
        /*0070*/                   S2R R9, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0080*/                   LDCU.64 UR16, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*0090*/                   LDCU.64 UR18, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*00a0*/                   LDCU.64 UR20, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 443
        /*00b0*/                   ULEA UR4, UP0, UR8, UR4, 0x1 ;
        /*00c0*/                   ULEA.HI.X UR5, UR8, UR5, URZ, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 444
        /*00d0*/                   MOV R2, UR4 ;
        /*00e0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*00f0*/                   LDCU UR4, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 444
        /*0100*/                   LDG.E.U16 R15, desc[UR14][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 427
        /*0110*/                   SHF.R.U32.HI R19, RZ, 0x6, R14 ;
        /*0120*/                   SGXT.U32 R19, R19, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0130*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 436
        /*0140*/                   UIMAD.WIDE.U32 UR4, UR8, UR4, URZ ;
        /*0150*/                   UIMAD UR7, UR6, UR8, URZ ;
        /*0160*/                   ULEA UR6, UP0, UR4, UR10, 0x1 ;
        /*0170*/                   UIADD3 UR5, UPT, UPT, UR5, UR7, URZ ;
        /*0180*/                   ULEA.HI.X UR4, UR4, UR11, UR5, 0x1, UP0 ;
        /*0190*/                   LEA R2, P0, R19.reuse, UR6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*01a0*/                   LDCU UR7, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 436
        /*01b0*/                   LEA.HI.X R3, R19, UR4, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*01c0*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 436
        /*01d0*/                   LDG.E.U16 R16, desc[UR14][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*01e0*/                   UIMAD.WIDE.U32 UR4, UR8, UR16, URZ ;
        /*01f0*/                   UIMAD UR12, UR9, UR8, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 436
        /*0200*/                   LDG.E.U16 R17, desc[UR14][R2.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0210*/                   USHF.R.S32.HI UR10, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0220*/                   UIMAD.WIDE.U32 UR6, UR8, UR7, URZ ;
        /*0230*/                   UIMAD UR13, UR10, UR8, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*0240*/                   ULEA UR11, UP0, UR4, UR18, 0x1 ;
        /*0250*/                   UIADD3 UR10, UPT, UPT, UR5, UR12, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0260*/                   ULEA UR9, UP1, UR6, UR20, 0x1 ;
        /*0270*/                   UIADD3 UR5, UPT, UPT, UR7, UR13, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 426
        /*0280*/                   ISETP.GE.U32.AND P0, PT, R9.reuse, 0x4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*0290*/                   ULEA.HI.X UR4, UR4, UR19, UR10, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*02a0*/                   IMAD.SHL.U32 R0, R14, 0x4, RZ ;
        /*02b0*/                   SHF.L.U32 R9, R9, 0x9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*02c0*/                   ULEA.HI.X UR6, UR6, UR21, UR5, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*02d0*/                   MOV R4, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*02e0*/                   CS2R R2, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*02f0*/                   LOP3.LUT R11, R9, 0x1fc, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*0300*/                   IMAD.U32 R5, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0310*/                   MOV R6, UR9 ;
        /*0320*/                   IMAD.U32 R7, RZ, RZ, UR6 ;
        /*0330*/                   CS2R R12, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 437
        /*0340*/                   IMAD.WIDE.U32 R4, R11.reuse, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*0350*/                   LDCU.64 UR10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0360*/                   IMAD.WIDE.U32 R6, R11, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*0370*/              @!P0 LDG.E.64 R2, desc[UR14][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0380*/              @!P0 LDG.E.64 R12, desc[UR14][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0390*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*03a0*/                   UIMAD.WIDE.U32 UR4, UR8, UR17, URZ ;
        /*03b0*/                   UIMAD UR6, UR6, UR8, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*03c0*/                   LOP3.LUT R18, R14, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*03d0*/                   UIADD3 UR5, UPT, UPT, UR5, UR6, URZ ;
        /*03e0*/                   ULEA UR7, UP0, UR4, UR10, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*03f0*/                   LEA R24, R18, R9, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*0400*/                   ULEA.HI.X UR5, UR4, UR11, UR5, 0x1, UP0 ;
        /*0410*/                   MOV R20, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 429
        /*0420*/                   IMAD R24, R19, 0x800, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0430*/                   CS2R R8, SRZ ;
        /*0440*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*0450*/                   IMAD.U32 R21, RZ, RZ, UR5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0460*/                   HFMA2 R25, -RZ, RZ, 1.625, 0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0470*/                   S2UR UR6, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0480*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*0490*/                   IMAD.WIDE.U32 R22, R24.reuse, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 429
        /*04a0*/                   IADD3 R0, PT, PT, R24, 0x1000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*04b0*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*04c0*/                   IMAD.SHL.U32 R26, R14, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*04d0*/              @!P0 LDG.E.128 R8, desc[UR14][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 438
        /*04e0*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*04f0*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0500*/                   LDCU UR5, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0510*/              @!P0 LDG.E.128 R4, desc[UR14][R20.64] ;
	// Store all stream results in one CTA tile.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0520*/                   LDCU.64 UR10, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0530*/                   ULEA UR6, UR6, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 425
        /*0540*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0550*/                   UIMAD.WIDE.U32 UR4, UR8, UR5, URZ ;
        /*0560*/                   UIMAD UR7, UR7, UR8, URZ ;
        /*0570*/                   UIADD3 UR5, UPT, UPT, UR5, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 444
        /*0580*/                   SHF.L.U32 R15, R15, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0590*/                   FMUL R15, R15, -1.4426950216293334961 ;
        /*05a0*/                   FSETP.GEU.AND P1, PT, R15, -126, PT ;
        /*05b0*/              @!P1 FMUL R15, R15, 0.5 ;
        /*05c0*/                   MUFU.EX2 R19, R15 ;
        /*05d0*/              @!P1 FMUL R19, R19, R19 ;
        /*05e0*/                   FADD R19, R19, 1 ;
        /*05f0*/                   FSETP.GT.AND P1, PT, R19, 8.50705917302346158658e+37, PT ;
	// Apply the per-stream gate, then add the residual.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 450
        /*0600*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
        /*0610*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
        /*0620*/                   FMUL R16, R16, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0630*/                   FMUL R16, R16, -1.4426950216293334961 ;
        /*0640*/               @P1 FMUL R19, R19, 0.25 ;
        /*0650*/                   MUFU.RCP R15, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 450
        /*0660*/                   FMUL R17, R17, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0670*/                   FSETP.GEU.AND P2, PT, R16, -126, PT ;
        /*0680*/                   FMUL R23, R17, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0690*/                   LOP3.LUT R17, R14, 0x1, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*06a0*/                   FSEL R14, R25, 1, P1 ;
        /*06b0*/                   FSETP.GEU.AND P3, PT, R23, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*06c0*/                   IMAD.MOV R17, RZ, RZ, -R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 445
        /*06d0*/                   SHF.L.U32 R20, R2, 0x10, RZ ;
        /*06e0*/                   IMAD.U32 R22, R3, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*06f0*/              @!P2 FMUL R16, R16, 0.5 ;
        /*0700*/                   FMUL R15, R15, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 441
        /*0710*/                   PRMT R14, R2, 0x7632, R14 ;
        /*0720*/                   PRMT R2, R3, 0x7632, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0730*/                   MUFU.EX2 R21, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 444
        /*0740*/                   PRMT R3, R12, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0750*/                   LOP3.LUT R17, R17, 0x440, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0760*/              @!P3 FMUL R23, R23, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 445
        /*0770*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*0780*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 444
        /*0790*/                   PRMT R16, R13, 0x7632, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*07a0*/                   LOP3.LUT R26, R17, 0x3f0, R26, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 445
        /*07b0*/                   IMAD.U32 R17, R13, 0x10000, RZ ;
        /*07c0*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
        /*07d0*/                   IMAD.U32 R19, R16, 0x10000, RZ ;
        /*07e0*/                   SHF.L.U32 R2, R2, 0x10, RZ ;
        /*07f0*/                   FFMA R13, R15.reuse, R3, R14 ;
        /*0800*/                   FFMA R14, R15.reuse, R17, R22 ;
        /*0810*/                   FFMA R12, R15.reuse, R12, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0820*/                   MUFU.EX2 R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 445
        /*0830*/                   FFMA R15, R15, R19, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0840*/                   STS.128 [R26+UR6], R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0850*/              @!P2 FMUL R21, R21, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0860*/                   SHF.L.U32 R20, R18, 0x4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0870*/              @!P3 FMUL R23, R23, R23 ;
        /*0880*/                   FADD R27, R21, 1 ;
        /*0890*/                   FADD R28, R23, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*08a0*/                   LOP3.LUT R16, R20, 0x440, RZ, 0x3c, !PT ;
        /*08b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*08c0*/                   FSETP.GT.AND P1, PT, R27, 8.50705917302346158658e+37, PT ;
        /*08d0*/                   FSETP.GT.AND P2, PT, R28, 8.50705917302346158658e+37, PT ;
        /*08e0*/               @P1 FMUL R27, R27, 0.25 ;
        /*08f0*/               @P2 FMUL R28, R28, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 451
        /*0900*/                   LDS.128 R20, [R20+UR6] ;
        /*0910*/                   LDS.128 R16, [R16+UR6] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0920*/                   MUFU.RCP R28, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0930*/                   ULEA UR6, UP0, UR4, UR10, 0x1 ;
        /*0940*/                   ULEA.HI.X UR5, UR4, UR11, UR5, 0x1, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0950*/                   MUFU.RCP R27, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0960*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0970*/                   MOV R3, UR5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0980*/                   FSEL R13, R25.reuse, 1, P2 ;
        /*0990*/                   FSEL R12, R25, 1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*09a0*/                   IMAD.WIDE.U32 R24, R24, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*09b0*/                   PRMT R14, R9, 0x7632, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*09c0*/                   IMAD.WIDE.U32 R2, R0, 0x2, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*09d0*/                   FMUL R0, R28, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*09e0*/                   PRMT R13, R8, 0x7632, R13 ;
        /*09f0*/                   PRMT R26, R10.reuse, 0x7632, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0a00*/                   FMUL R12, R27, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*0a10*/                   SHF.L.U32 R27, R10, 0x10, RZ ;
        /*0a20*/                   IMAD.U32 R15, R9, 0x10000, RZ ;
        /*0a30*/                   PRMT R10, R11, 0x7632, R10 ;
        /*0a40*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
        /*0a50*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 450
        /*0a60*/                   FADD R9, R12, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*0a70*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*0a80*/                   SHF.L.U32 R26, R26, 0x10, RZ ;
        /*0a90*/                   IMAD.U32 R12, R10, 0x10000, RZ ;
        /*0aa0*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
        /*0ab0*/                   FFMA R8, R9.reuse, R20, R8 ;
        /*0ac0*/                   FFMA R13, R9.reuse, R21, R13 ;
        /*0ad0*/                   FFMA R10, R9.reuse, R16, R27 ;
        /*0ae0*/                   FFMA R15, R9.reuse, R22, R15 ;
        /*0af0*/                   FFMA R14, R9.reuse, R23, R14 ;
        /*0b00*/                   FFMA R27, R9.reuse, R17, R26 ;
        /*0b10*/                   FFMA R11, R9.reuse, R18, R11 ;
        /*0b20*/                   FFMA R12, R9, R19, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0b30*/                   F2FP.BF16.F32.PACK_AB R8, R13, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 450
        /*0b40*/                   FADD R13, R0, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0b50*/                   F2FP.BF16.F32.PACK_AB R9, R14, R15 ;
        /*0b60*/                   F2FP.BF16.F32.PACK_AB R10, R27, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*0b70*/                   PRMT R14, R5, 0x7632, R14 ;
        /*0b80*/                   IMAD.U32 R27, R6.reuse, 0x10000, RZ ;
        /*0b90*/                   PRMT R15, R6, 0x7632, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 455
        /*0ba0*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*0bb0*/                   PRMT R0, R4, 0x7632, R0 ;
        /*0bc0*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
        /*0bd0*/                   PRMT R6, R7, 0x7632, R6 ;
        /*0be0*/                   FFMA R27, R13, R16, R27 ;
        /*0bf0*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*0c00*/                   FFMA R14, R13, R23, R14 ;
        /*0c10*/                   SHF.L.U32 R4, R4, 0x10, RZ ;
        /*0c20*/                   SHF.L.U32 R0, R0, 0x10, RZ ;
        /*0c30*/                   FFMA R5, R13, R22, R5 ;
        /*0c40*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
        /*0c50*/                   FFMA R4, R13, R20, R4 ;
        /*0c60*/                   SHF.L.U32 R15, R15, 0x10, RZ ;
        /*0c70*/                   FFMA R21, R13.reuse, R21, R0 ;
        /*0c80*/                   SHF.L.U32 R6, R6, 0x10, RZ ;
        /*0c90*/                   FFMA R7, R13.reuse, R18, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0ca0*/                   F2FP.BF16.F32.PACK_AB R11, R12, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*0cb0*/                   FFMA R16, R13, R17, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0cc0*/                   F2FP.BF16.F32.PACK_AB R12, R21, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 452
        /*0cd0*/                   FFMA R6, R13, R19, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 456
        /*0ce0*/                   F2FP.BF16.F32.PACK_AB R13, R14, R5 ;
        /*0cf0*/              @!P0 STG.E.128 desc[UR14][R24.64], R8 ;
        /*0d00*/                   F2FP.BF16.F32.PACK_AB R14, R16, R27 ;
        /*0d10*/                   F2FP.BF16.F32.PACK_AB R15, R6, R7 ;
        /*0d20*/               @P0 EXIT ;
        /*0d30*/                   STG.E.128 desc[UR14][R2.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 403
        /*0d40*/                   EXIT ;
.L_x_0:
        /*0d50*/                   BRA `(.L_x_0);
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
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
