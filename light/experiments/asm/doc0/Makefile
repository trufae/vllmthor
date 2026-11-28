# Use the active Triton environment, or the existing compiler venv on the Thor.
ifndef PYTHON
PYTHON := python3
ifeq ($(shell python3 -c 'import triton' >/dev/null 2>&1 && echo yes),)
ifneq ($(wildcard $(HOME)/tensorrt-edgellm-workspace/venv/bin/python),)
PYTHON := $(HOME)/tensorrt-edgellm-workspace/venv/bin/python
endif
endif
endif

PTXAS ?= $(shell "$(PYTHON)" -c 'from triton.backends.nvidia.compiler import get_ptxas; print(get_ptxas(110).path)')
PTX := _score.ptx _choose.ptx _local_winners.ptx _target_winner.ptx _complete.ptx \
       _small_routes.ptx extend_draft_depth8.ptx extend_draft_depth9.ptx
compile = "$(PYTHON)" compile_ptx.py "$<" "$@"

.PHONY: all ptx
.DELETE_ON_ERROR:
all: ptx
ptx: $(PTX)

# Signatures follow the Python parameters. Integers and None are constexprs.
# The captured specializations have aligned pointers and the indicated i32 multiples.
_score.ptx: ../../../kernels/shortlist.py
	$(compile) _score 4 '*bf16 *bf16 *bf16 *bf16 *fp32 *i32 *fp32 i32:16 fp32 16 256 256 1 1'

_choose.ptx: ../../../kernels/shortlist.py
	$(compile) _choose 4 '*i32 *fp32 *i64 *fp32 *i64 i32:16 1024 1'

_local_winners.ptx: ../../runtime/kernels/selection.py
	$(compile) _local_winners 4 '*bf16 *bf16 *fp32 *i32 i32:16 i32:16 fp32 32768 64 512 1 1'

_target_winner.ptx: ../../runtime/kernels/selection.py
	$(compile) _target_winner 1 '*fp32 *i32 *i64 *i64 64 64 1'

_complete.ptx: ../../runtime/kernels/consensus.py
	$(compile) _complete 1 '*i64 *i32 *i64 *i32 *i32 65535 7'

_small_routes.ptx: ../../../kernels/routes.py
	$(compile) _small_routes 4 '*i32 *i32 *i32 *i32 64 128 64 64 64 4096'

extend_draft_depth8.ptx extend_draft_depth9.ptx: extend_draft_depth%.ptx: ../../runtime/kernels/draft_extension.py
	$(compile) extend_draft 4 '*i64 *i32 *i32 *i64 None 262144 $* 1024'

$(PTX): compile_ptx.py Makefile

# Assemble a hand-edited copy with the same Thor backend options as Triton.
%.cubin: %.ptx
	"$(PTXAS)" -arch=sm_110a -lineinfo --regAllocOptLevel=2 -v "$<" -o "$@"
