# GEMV4 · Eight-position transposed packed INT8 fold

The transposed tensor-core tile puts the live position in one of eight columns. It uses two 128-coefficient tiles and carries the FP32 accumulator across them. It applies to the serial packed INT8 head with one position, 256 coefficients and 8,192–49,152 shortlist rows. The experimental launcher defaults to `INKLING2_DRAFT_FOLD_KERNEL=transpose8`. Set the variable to `stages2` to compare the earlier fold. [Kernel](../../inkling_kernels/gemv_q8.py) · [Experimental launcher](../run-experimental.sh)

On Thor the repeat fell from 18.494 to 12.718 µs for one 32K fold and from 208.460 to 167.728 µs for seven dependent picks. The 3,145,728 held-out BF16 values, cancellation fixtures and draft IDs matched the two-stage kernel. The matched Pocket Mai serving comparison is pending. [Experiment and reproduction](../experiments/doc/experiment-q8-transposed-fold.md) · [Raw readings](../experiments/results/q8-transposed-fold-thor.json)
