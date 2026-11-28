# E4M3 target attention cache on Thor

Test whether fewer bytes per cached key and value improve long-context latency without introducing stale build answers or losing patch passes. Keep the same fixed seven-proposal decoder and the same 16 GiB total cache reservation for the main comparison. The candidate uses the existing unit-scale E4M3 attention store and reader. It changes the physical page specification for each selected target layer and loop visit. Compare BF16 everywhere, E4M3 on global attention only, and E4M3 on both global and sliding-window attention. Convolution and DSpark use BF16. Health checks the installed target cache tensors and reports bytes accessible to each layer type. These logical sizes differ from total resident memory reserved by the allocator. [Layer setup and inventory](../runtime/kernels/attention_cache.py)

First compare the SM110 reader on packed E4M3 against the same values dequantized to BF16. Exercise one query, eight verification rows and 96 prefill rows with local and global attention and shuffled physical cache pages. Record differences from the original unquantized inputs separately. Then compare nine fixed requests, three sdb patches, twelve repository questions and the [cold, warm and revised snapshot tasks](experiment-snapshot-reuse.md) at three context sizes. For modified attention, expect output IDs to be able to change. Check stale, incorrect and missing fields independently and retain the closing BF16 run. [Numerical check](../check_attention_cache.py) · [Shared coding workload](experiment-verified-vocabulary.md)

The Thor reader passed all six numerical cases. E4M3 and its dequantized BF16 reference produced identical output and log-sum-exp tensors in every case. Against the original BF16 inputs, the largest absolute output difference was 0.06249 and the largest log-sum-exp difference was 0.02309. This establishes that the measured difference comes from rounding the cache values in this test. Full-server memory, speed and Pocket Mai quality comparisons are queued. [Thor numerical results](../results/sm110-attention-reader.json)

```sh
docker exec inkling-light python3 /work/light/experiments/check_attention_cache.py /tmp/attention-reader.json
light/run-inkling-light.sh --draft-metrics --sampler native --attention-kv global
python3 light/experiments/pmai_snapshot_benchmark.py /tmp/fp8-global-rebuild.json --layout rebuild
```
