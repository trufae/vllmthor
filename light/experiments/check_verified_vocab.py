"""Check rolling shortlist addresses, mappings and exact packed rows under CUDA graph replay."""

import _light_path

import argparse
import json
import torch
from verified_vocab import RollingDraftVocabulary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-kernel", choices=("torch", "fused128", "fused256"), default="torch")
    parser.add_argument("--refresh-upload", choices=("sync", "pinned"), default="sync")
    args = parser.parse_args()
    vocab = RollingDraftVocabulary(1024, "stock", 64, args.refresh_kernel, args.refresh_upload)
    n = 200058
    rows = torch.arange(n, device="cuda", dtype=torch.int64)
    vocab.full = ((rows % 109).to(torch.int8).unsqueeze(1), rows.float(), (rows % 73).to(torch.int8).unsqueeze(1),
                  rows.float() / n, rows.bfloat16(), (rows % 15).bfloat16().unsqueeze(1))
    vocab.ids = torch.empty(vocab.size, device="cuda", dtype=torch.long)
    vocab.local = [t.new_empty((vocab.size, *t.shape[1:])) for t in vocab.full]
    vocab.prepare([100019, 100020, 100019])
    base = vocab.ids.clone()
    initial = [t.data_ptr() for t in (vocab.ids, *vocab.local)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mapped = vocab.ids.clone()
        packed = [t.clone() for t in vocab.local]

    def check():
        graph.replay()
        assert initial == [t.data_ptr() for t in (vocab.ids, *vocab.local)]
        assert all(torch.equal(local, full.index_select(0, mapped)) for local, full in zip(packed, vocab.full))
        ids = mapped.tolist()
        assert len(set(ids)) == vocab.size
        assert set(range(199998, 200058)).issubset(ids)
        return set(ids)

    check()
    inserted = [111111, 111112, 111113]
    vocab.observe([inserted[0]] * 63)
    check()
    assert torch.equal(base, mapped) and vocab.refreshes == 0
    vocab.observe(inserted[1:] + [inserted[0]])
    assert set(inserted).issubset(check()) and vocab.refreshes == 1
    for _ in range(5):
        vocab.observe([111114] * 64)
        check()
    assert set(inserted).isdisjoint(check())
    vocab.prepare([100019, 100020, 100019])
    check()
    assert torch.equal(base, mapped)
    vocab.prepare([100021])
    assert 100021 in check() and 100019 not in check()
    snapshots = []
    if args.refresh_upload == "pinned":
        # Queue the copies and graph reads without synchronizing the host between submissions.
        for step in range(64):
            desired = {i: 110000 + step * 32 + i for i in range(1 + step % 32)}
            vocab.replace(desired)
            graph.replay()
            snapshots.append((desired, mapped.clone(), [t.clone() for t in packed]))
        for desired, actual, local in snapshots:
            expected = [desired.get(i, token) for i, token in enumerate(vocab.previous)]
            assert actual.tolist() == expected
            assert all(torch.equal(rows, src.index_select(0, actual)) for src, rows in zip(vocab.full, local))
    print(json.dumps(dict(device=torch.cuda.get_device_name(), rows=vocab.size, refreshes=vocab.refreshes,
                          changed_rows=vocab.changed_rows, checked_tensors=len(vocab.local),
                          unchanged_addresses=True, restored_original=True, pinned_controls=60,
                          refresh_kernel=args.refresh_kernel, refresh_upload=args.refresh_upload,
                          queued_snapshots=len(snapshots))))


if __name__ == "__main__":
    main()
