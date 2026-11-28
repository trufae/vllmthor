"""Account for GPU-idle intervals in single-device Nsight exports of real Pocket Mai requests."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def merged(intervals):
    result = []
    for begin, end in sorted(intervals):
        if result and result[-1][1] >= begin:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((begin, end))
    return result


def duration(intervals):
    return sum(end - begin for begin, end in merged(intervals))


def intersections(intervals, begin, end):
    return [(max(lo, begin), min(hi, end)) for lo, hi in intervals if lo < end and hi > begin]


def ms(ns):
    return round(ns / 1_000_000, 5)


def launch_history(db, kernels):
    """Classify launches by what was already observed in this device/process capture."""
    device, pid = kernels[0][4:]
    selected = {(r[0], r[3]) for r in kernels}
    seen_capture, seen_range = set(), set()
    result = {}
    for begin, correlation, *settings in db.execute("""
            select start,correlationId,mangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,
                   registersPerThread,staticSharedMemory,dynamicSharedMemory
            from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? and globalPid=?
            order by start,end,correlationId
            """, (device, pid)):
        key, signature = (begin, correlation), tuple(settings)
        if key in selected:
            if key in result:
                raise ValueError("Two kernels have the same start and launch correlation")
            result[key] = ("repeat_in_range" if signature in seen_range else
                           "seen_before_range" if signature in seen_capture else "first_in_capture")
            seen_range.add(signature)
        seen_capture.add(signature)
    if len(result) != len(kernels):
        raise ValueError("Missing CUDA launch settings for a measured kernel")
    return result


def account(path, nvtx_range=None, *, classify_launches=False):
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        kernels = db.execute("""
            select k.start,k.end,s.value,k.correlationId,k.deviceId,k.globalPid
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
            order by k.start
        """).fetchall()
        if nvtx_range is not None:
            ranges = db.execute("""
                select n.start,n.end from NVTX_EVENTS n left join StringIds s on s.id=n.textId
                where coalesce(n.text,s.value)=? and n.end>n.start
            """, (nvtx_range,)).fetchall()
            if len(ranges) != 1:
                raise ValueError(f"Expected one complete NVTX range named {nvtx_range}")
            low, high = ranges[0]
            kernels = [r for r in kernels if r[0] < high and r[1] > low]
            if any(r[0] < low or r[1] > high for r in kernels):
                raise ValueError("A device kernel straddles the requested NVTX range")
        if not kernels or len({(r[4], r[5]) for r in kernels}) != 1:
            raise ValueError("Expected kernel activity in a single measured device and process")
        device, pid = kernels[0][4:]
        history = launch_history(db, kernels) if classify_launches else {}
        events = list(kernels)
        for kind in ("MEMCPY", "MEMSET"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table in tables:
                events.extend(db.execute(f"select start,end,?,correlationId,deviceId,globalPid from {table} "
                                         "where deviceId=? and globalPid=?", (kind, device, pid)))
        calls = db.execute("""
            select r.start,r.end,s.value,r.correlationId,r.globalTid from CUPTI_ACTIVITY_KIND_RUNTIME r
            join StringIds s on s.id=r.nameId order by r.start
        """).fetchall()
    if nvtx_range is not None:
        events = [r for r in events if low <= r[0] and r[1] <= high]
        calls = [r for r in calls if r[0] < high and r[1] > low]
    by_id = {r[3]: r for r in calls}
    if len(by_id) != len(calls) or any(e[3] not in by_id for e in events):
        raise ValueError("Device activities must match unambiguous CUDA API records")
    first, last = kernels[0][0], max(r[1] for r in kernels)
    events = sorted((max(a, first), min(b, last), n, c) for a, b, n, c, _, _ in events if a < last and b > first)
    idle = []
    cursor = first
    for begin, end, name, correlation in events:
        if begin > cursor:
            idle.append((cursor, begin, name, by_id[correlation]))
        cursor = max(cursor, end)
    occupied = duration((a, b) for a, b, _, _ in events)
    kernel_time = duration((r[0], r[1]) for r in kernels)
    idle_time = sum(b-a for a, b, _, _ in idle)
    if idle_time + occupied != last - first:
        raise ValueError("Device intervals do not partition the kernel capture")
    call_types, call_counts, dispatch, gaps = Counter(), Counter(), Counter(), []
    by_api = {}
    for begin, end, name, _, _ in calls:
        by_api.setdefault(name, []).append((begin, end))
    all_api = merged((r[0], r[1]) for r in calls)
    history_totals = {}
    device_idle = [(a,b) for a,b,_,_ in idle]
    for name, intervals in by_api.items():
        call_counts[name] = len(intervals)
        call_types[name] = sum(duration(intersections(device_idle, a, b)) for a, b in merged(intervals))
    # Split each gap around the actual host API that enqueued the next observed device activity.
    for a, b, name, (entered, returned, api, correlation, tid) in idle:
        enter = min(b, max(a, entered))
        leave = min(b, max(enter, returned))
        dispatch.update(before_next_api=enter-a, inside_next_api=leave-enter, after_next_api=b-leave)
        if classify_launches:
            category = ("copy_or_memset" if name in ("MEMCPY", "MEMSET") else history[(b, correlation)])
            group = history_totals.setdefault(category, Counter())
            group.update(idle_gaps=1, idle_ns=b-a, before_next_api_ns=enter-a,
                         gaps_at_least_one_ms=int(b-a >= 1_000_000))
        if b-a >= 1_000_000:
            gaps.append(dict(duration_ms=ms(b-a), next_activity=name, api=api, correlation=correlation,
                             before_api_ms=ms(enter-a), inside_api_ms=ms(leave-enter), after_api_ms=ms(b-leave)))
    api_idle = sum(duration(intersections(all_api, a, b)) for a, b, _, _ in idle)
    report = dict(kernel_launches=len(kernels), device_activities=len(events), api_threads=len({r[4] for r in calls}),
                elapsed_ms=ms(last-first), kernel_busy_ms=ms(kernel_time), copy_or_set_only_ms=ms(occupied-kernel_time),
                idle_ms=ms(idle_time), idle_gaps=len(idle), idle_during_any_cuda_api_ms=ms(api_idle),
                idle_outside_cuda_apis_ms=ms(idle_time-api_idle), idle_by_next_enqueue_ms={k:ms(v) for k,v in dispatch.items()},
                kernel_enqueues=dict(Counter(by_id[r[3]][2] for r in kernels)),
                distinct_kernel_enqueues=len({r[3] for r in kernels}),
                idle_overlaps_by_api={k:dict(calls=call_counts[k], overlapping_idle_ms=ms(v)) for k,v in call_types.most_common()},
                gaps_at_least_one_ms=sorted(gaps, key=lambda r:-r["duration_ms"]))
    if classify_launches:
        counts = Counter(history.values())
        counts["copy_or_memset"] = len(events)-len(kernels)
        if sum(g["idle_ns"] for g in history_totals.values()) != idle_time:
            raise ValueError("Launch history does not account for all device idle time")
        report["launch_history"] = {}
        for category, count in counts.items():
            group = history_totals.get(category, Counter())
            report["launch_history"][category] = dict(device_activities=count, idle_gaps=group["idle_gaps"],
                idle_ms=ms(group["idle_ns"]), before_next_api_ms=ms(group["before_next_api_ns"]),
                gaps_at_least_one_ms=group["gaps_at_least_one_ms"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--decode", type=Path)
    p.add_argument("--copy", type=Path, required=True)
    p.add_argument("--ranges", nargs="+", help="Analyze the copy trace by named, synchronized NVTX ranges")
    p.add_argument("--launch-history", action="store_true", help="Group idle time by earlier uses of the same CUDA launch shape")
    args = p.parse_args()
    result = {"decode": account(args.decode, classify_launches=args.launch_history)} if args.decode else {}
    result["copy"] = ({name: account(args.copy, name, classify_launches=args.launch_history) for name in args.ranges}
                      if args.ranges else account(args.copy, classify_launches=args.launch_history))
    args.output.write_text(json.dumps(result, indent=2)+"\n")
