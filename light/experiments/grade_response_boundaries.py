"""Compare fixed-length Inkling outputs through the first assistant-message end marker."""

import argparse
import hashlib
import json
from pathlib import Path


# Tokenizer and model config at the pinned Inkling-2-Mini revision.
REVISION = 'c9d028302cd0f035fdf8e7e91f089a4ce94d2195'
ENDS = {200010: '<|end_message|>', 200006: '<|content_model_end_sampling|>'}


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def boundary(ids):
    for i, token in enumerate(ids):
        if token in ENDS:
            return dict(visible_tokens=i, visible_sha256=digest(ids[:i]), terminator=ENDS[token],
                        tokens_after=len(ids)-i-1)
    return dict(visible_tokens=len(ids), visible_sha256=digest(ids), terminator=None, tokens_after=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('reports', type=Path, nargs='+')
    args = p.parse_args()
    raw = {f: json.loads(f.read_text()) for f in sorted({args.control, *args.reports})}
    ref = raw[args.control]
    visible = {}
    for f, trial in raw.items():
        if trial['light']['revision'] != REVISION or trial['native_chat'] or trial.get('natural_stop'):
            raise ValueError(f'Expected fixed-length direct Inkling framing in {f}')
        if any(t['ids'] != ref['prompts'][name]['ids'] for name, t in trial['prompts'].items()):
            raise ValueError(f'Different prompt IDs in {f}')
        for r in trial['records']:
            if r['arm'] != 'checked' or r['tokens'] != ref['tokens']:
                raise ValueError(f'Expected equal-length checked replies in {f}')
            if 'token_ids' in r:
                ids = r['token_ids']
                if digest(ids) != r['digest'] or len(ids) != r['tokens']:
                    raise ValueError(f'Invalid recorded output in {f}')
                visible[r['digest']] = boundary(ids)
    control = {(r['prompt'], r['repeat']):r['digest'] for r in ref['records']}
    reports = {}
    for f, trial in raw.items():
        rows=[]
        for r in trial['records']:
            ref_id = control[(r['prompt'], r['repeat'])]
            key = r['digest']
            match = key == ref_id
            b = visible.get(key)
            ref_boundary = visible.get(ref_id)
            if match:
                same = True
            elif b is not None and ref_boundary is not None:
                same = b['visible_sha256'] == ref_boundary['visible_sha256']
            elif any(x is not None and x['terminator'] is None for x in (b, ref_boundary)):
                # A full-length first message can only match another equal-length
                # stream if the complete IDs match. The full digests differ.
                same = False
            else:
                same = None
            rows.append(dict(workload=r['prompt'], repeat=r['repeat'], output=key, raw_match=match,
                             visible_match=same, both_payloads_available=b is not None and ref_boundary is not None,
                             differs_only_after_message=(not match and same) if same is not None else None))
        reports[f.name]=rows
    args.output.write_text(json.dumps(dict(revision=REVISION, control=args.control.name, terminators=ENDS,
                                          boundaries=visible, runs=reports), indent=2)+'\n')


if __name__ == '__main__':
    main()
