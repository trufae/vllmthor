#!/usr/bin/env python3
"""Summarize kernel time and launch counts in a bounded Nsight Systems SQLite export."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("range", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nvtx-range", help="Summarize one synchronized NVTX region and exclude its cache primer")
    args = parser.parse_args()
    with sqlite3.connect(f"file:{args.sqlite.resolve()}?mode=ro", uri=True) as db:
        scope = ""
        bounds = ()
        if args.nvtx_range:
            ranges = db.execute("""select n.start,n.end from NVTX_EVENTS n left join StringIds s on s.id=n.textId
                                   where coalesce(n.text,s.value)=? and n.end>n.start""", (args.nvtx_range,)).fetchall()
            if len(ranges) != 1:
                raise ValueError(f"Expected one complete region named {args.nvtx_range}")
            bounds = ranges[0]
            first, last = bounds
            if db.execute("""select count(*) from CUPTI_ACTIVITY_KIND_KERNEL
                             where start<? and end>? and (start<? or end>?)""", (last, first, first, last)).fetchone()[0]:
                raise ValueError("A device kernel extends across the requested range")
            scope = " and k.start>=? and k.end<=?"
        rows = db.execute(f"""
            SELECT s.value, COUNT(*), SUM(k.end-k.start), MIN(k.end-k.start), MAX(k.end-k.start)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            WHERE k.end>k.start {scope}
            GROUP BY s.value ORDER BY SUM(k.end-k.start) DESC
        """, bounds).fetchall()
        intervals = db.execute(f"""
            SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.demangledName WHERE k.end > k.start {scope}
        """, bounds).fetchall()
    if not rows:
        raise ValueError("Capture contains no CUDA kernel activity")
    total = sum(row[2] for row in rows)
    events = sorted((tick, i, entering) for i, (start, end, _) in enumerate(intervals)
                    for tick, entering in ((start, True), (end, False)))
    active = set()
    exclusive = Counter()
    busy = 0
    previous = events[0][0]
    for tick, i, entering in events:
        if active:
            busy += tick - previous
            if len(active) == 1:
                exclusive[intervals[next(iter(active))][2]] += tick - previous
        if entering:
            active.add(i)
        else:
            active.remove(i)
        previous = tick
    kernels = [dict(name=name, launches=count, total_ms=round(duration/1e6, 4),
                    exclusive_ms=round(exclusive[name]/1e6, 4),
                    percent_summed_gpu=round(100*duration/total, 3), min_us=round(low/1e3, 3),
                    max_us=round(high/1e3, 3)) for name, count, duration, low, high in rows]
    result = dict(capture=json.loads(args.range.read_text()), kernel_launches=sum(row[1] for row in rows),
                  summed_kernel_ms=round(total/1e6, 4), gpu_busy_ms=round(busy/1e6, 4),
                  first_to_last_kernel_ms=round((events[-1][0]-events[0][0])/1e6, 4),
                  kernels=kernels)
    if args.nvtx_range:
        result["nvtx_range"] = args.nvtx_range
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
