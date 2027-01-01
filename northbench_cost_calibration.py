"""NorthBench: measured-cost decode grouping on one MLX model.

Use beside northbench_requests.py, northbench_batch.py, northbench_adaptive.py,
northbench_decode.py, bench.py and receipt.png.

Calibration: fixed-input, fixed-length decode forward calls, offline.
Validation: fresh, natural greedy generation, comparing singleton round
robin, the existing fill-ratio heuristic (pair width), and a cost planner.
No model weights, prompts, or image inputs are changed between validation
policies. This is a ready-cohort experiment, not a live HTTP scheduler.

The budget covers exposed KV array extents at operation boundaries only.
The estimated envelope is deliberately conservative but is NOT a hard
bound on unified memory, transient allocations, or OOM risk.
"""
import argparse
from dataclasses import dataclass, asdict
from functools import lru_cache
from importlib.metadata import version
import json
from math import ceil, isfinite
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

from northbench_decode import MODEL, QUESTION
from northbench_requests import Job, Runner, MIB, cache_size
from northbench_batch import merge_caches, evaluate_cache, state_size
from northbench_adaptive import Group, grouped_decode, plan_groups


def ms():
    return perf_counter() * 1000


def mib(n):
    return round(n / MIB, 2)


@dataclass(frozen=True)
class Cost:
    lengths: tuple
    tick_ms: float
    merge_ms: float
    peak_bytes: int
    steps: int

    def __post_init__(self):
        if (len(self.lengths) not in (1, 2) or min(self.lengths) < 1
                or self.steps < 1 or self.peak_bytes < 1
                or not isfinite(self.tick_ms) or self.tick_ms <= 0
                or not isfinite(self.merge_ms) or self.merge_ms < 0):
            raise ValueError("Invalid cost sample")


def nearest(costs, lengths, max_error=.10):
    """Use only measured width and nearby shapes; never extrapolate blindly."""
    lengths = tuple(sorted(lengths))
    candidates = []
    for c in costs:
        if len(c.lengths) != len(lengths):
            continue
        error = max(abs(a-b)/b for a,b in zip(lengths, c.lengths))
        if error <= max_error:
            candidates.append((error, c))
    return min(candidates, key=lambda x: x[0])[1] if candidates else None


def reserve(p):
    # Estimated conservative envelope, NOT a correctness proof for new shapes.
    return (ceil(p.peak_bytes * 1.20 / MIB) + 8) * MIB


def quote_pair(a, b, pair, na, nb, margin=.15):
    """Compare estimated total decode compute for capped requests.

    Counts are maximum possible forwards (cap - 1), NOT predicted real
    generation lengths. Assume the remaining row in a compacted batch
    can cost as much as the original batch tick. Margin requires a
    meaningful saving relative to the singleton estimate.
    """
    if any(c is None for c in (a, b, pair)):
        return None
    if max(na, nb) > min(a.steps, b.steps, pair.steps):
        return None
    overlap = min(na, nb)
    if overlap <= 0:
        return None
    solo = na*a.tick_ms + nb*b.tick_ms
    tail = (na-overlap)*max(a.tick_ms, pair.tick_ms)
    tail += (nb-overlap)*max(b.tick_ms, pair.tick_ms)
    batch = pair.merge_ms + overlap*pair.tick_ms + tail
    # 5ms fixed buffer for compaction / dispatch, not independently profiled.
    batch += 5
    saving = solo-batch
    tick_gain = a.tick_ms+b.tick_ms-pair.tick_ms
    break_even = None if tick_gain <= 0 else ceil((pair.merge_ms+5)/tick_gain)
    return dict(solo_ms=solo, pair_ms=batch, saving_ms=saving,
                break_even_forwards=break_even,
                eligible=saving > margin*solo, reserve_bytes=reserve(pair))


def plan_partition(lengths, caps, costs, budget, margin=.15):
    """Exact bounded-window matching over all singleton/pair partitions.

    Maximize estimated saved decode compute subject to the sum of each
    group's estimated startup/steady KV envelopes. The all-singleton
    fallback is selected when no sufficiently profitable safe pair exists.
    Unknown shapes fail closed in this experimental planner.
    """
    n = len(lengths)
    if n != len(caps) or not 1 <= n <= 8 or min(caps) < 1 or budget <= 0:
        raise ValueError("Expected 1..8 requests, positive caps and budget")
    solo = [nearest(costs, [l]) for l in lengths]
    if any(c is None for c in solo):
        raise ValueError("Singleton shape outside calibration coverage")
    if any(cap-1 > c.steps for c, cap in zip(solo, caps)):
        raise ValueError("Decode cap outside calibration coverage")
    singles = [reserve(c) for c in solo]
    pair_quotes = {}
    for i in range(n):
        for j in range(i+1,n):
            p = nearest(costs, [lengths[i], lengths[j]])
            q = quote_pair(solo[i], solo[j], p, caps[i]-1, caps[j]-1, margin)
            if q is not None:
                pair_quotes[i,j] = q

    @lru_cache(None)
    def solve(remaining, left):
        if not remaining:
            return 0.0, ()
        i, *rest = remaining
        best = None
        options = [((i,), singles[i], 0.0)]
        options.extend(((i,j), q["reserve_bytes"], q["saving_ms"])
                       for j in rest if (q := pair_quotes.get((i,j))) and q["eligible"])
        for group, need, gain in options:
            if need > left:
                continue
            sub = solve(tuple(j for j in rest if j not in group), left-need)
            if sub is None:
                continue
            candidate = (gain+sub[0], (group,)+sub[1])
            if best is None or candidate[0] > best[0]:
                best = candidate
        return best

    best = solve(tuple(range(n)), budget)
    if best is None:
        raise ValueError("No partition fits estimated KV budget; increase budget or shrink window")
    gain, groups = best
    reserved = sum(singles[g[0]] if len(g)==1 else pair_quotes[g]["reserve_bytes"]
                   for g in groups)
    return groups, dict(estimated_saving_ms=gain, estimated_reserved_bytes=reserved,
                        candidates=[dict(rows=[i,j], **q) for (i,j),q in pair_quotes.items()])


def cleanup(runner, states, groups):
    for group in groups:
        if group.cache is not None:
            group.cache.clear()
            group.cache = None
    for state in states:
        state.cache = state.rope_deltas = None
    runner.mx.synchronize()
    runner.mx.clear_cache()


def memory(states, groups):
    size = state_size(states)
    if size is None:
        raise RuntimeError("Unknown independent cache representation")
    for group in groups:
        if group.cache is not None:
            n = cache_size(group.cache)
            if n is None:
                raise RuntimeError("Unknown merged cache representation")
            size += n
    return size


def forward(runner, group):
    mx = runner.mx
    if group.cache is None:
        if len(group.rows) != 1:
            raise RuntimeError("Unmerged group")
        return [runner.advance(group.rows[0])]
    inputs = mx.array([[s.pending] for s in group.rows], dtype=mx.int32)
    deltas = mx.concatenate([s.rope_deltas.reshape(1,1) for s in group.rows], axis=0)
    output = runner.lm(inputs, cache=group.cache, rope_deltas=deltas, logits_to_keep=1)
    if tuple(output.logits.shape[:2]) != (len(group.rows), 1):
        raise RuntimeError("Unexpected logits shape")
    ids = mx.argmax(output.logits[:, -1, :], axis=-1).tolist()
    del output
    mx.synchronize()
    return [int(x) for x in ids]


def merge(runner, group, check):
    if len(group.rows) == 1:
        return 0.0
    t = ms()
    group.cache = merge_caches(runner, group.rows)
    # Count both cache representations before releasing original references.
    check()
    for state in group.rows:
        state.cache = None
    runner.mx.synchronize()
    check()
    return ms()-t


def calibrate(runner, jobs, steps, budget):
    """Every tick feeds a fixed prefill-predicted token per row.

    We still execute the real language-model forward and argmax. The
    prediction is discarded. EOS cannot shorten the measurement window.
    These outputs are NOT used as an accuracy benchmark.
    """
    states, groups = [], []
    runner.mx.clear_cache()
    peak = 0
    def check():
        nonlocal peak
        current = memory(states, groups)
        peak = max(peak, current)
        if current > budget:
            raise RuntimeError(f"Calibration KV exceeds {mib(budget)} MiB at checked boundary")
    try:
        for job in jobs:
            states.append(runner.prefill(job, steps+1))
            check()
        group = Group(list(states))
        groups.append(group)
        lengths = tuple(sorted(s.input_tokens for s in states))
        merge_ms = merge(runner, group, check)
        # First forward is intentionally included: a short request pays it.
        times = []
        for _ in range(steps):
            t = ms()
            forward(runner, group)
            elapsed = ms()-t
            times.append(elapsed)
            check()
        return Cost(lengths, sum(times)/steps, merge_ms, peak, steps), times
    finally:
        cleanup(runner, states, groups)


def validate(runner, jobs, caps, mode, costs, budget):
    states, groups, steps = [], [], []
    completion = {}
    mx = runner.mx
    mx.clear_cache()
    mx.synchronize()
    mx.reset_peak_memory()
    peak = 0
    def check():
        nonlocal peak
        current = memory(states, groups)
        peak = max(peak, current)
        if current > budget:
            raise RuntimeError(f"{mode}: KV exceeds {mib(budget)} MiB at checked boundary")
    try:
        begin = ms()
        for job, cap in zip(jobs, caps):
            states.append(runner.prefill(job, cap))
            check()
        prefill_ms = ms()-begin
        prefill_peak = mx.get_peak_memory()
        mx.reset_peak_memory()
        start = ms()
        decision = None
        if mode == "solo":
            groups = [Group([s]) for s in states]
        elif mode == "heuristic":
            groups = plan_groups(states, max_batch=2)
        elif mode == "cost":
            indices, decision = plan_partition(
                [s.input_tokens for s in states], caps, costs, budget)
            groups = [Group([states[i] for i in g]) for g in indices]
        else:
            raise ValueError("Unknown mode")
        plan_ms = ms()-start
        partition = [[s.job.name for s in g.rows] for g in groups]
        print(f"  {mode} groups: {partition}", flush=True)
        if decision:
            for q in decision["candidates"]:
                print(f"    {q['rows']}: estimated solo {q['solo_ms']:.1f} ms, "
                      f"pair {q['pair_ms']:.1f} ms | choose-eligible {q['eligible']}")
        merge_ms = sum(merge(runner, g, check) for g in groups)
        compact_ms = 0.0
        def shrink(g, keep):
            nonlocal compact_ms
            t = ms()
            if g.cache is not None:
                if keep:
                    idx = mx.array(keep, dtype=mx.int32)
                    for layer in g.cache:
                        layer.filter(idx)
                        if int(layer.keys.shape[0]) != len(keep):
                            raise RuntimeError("Cache compaction misaligned rows")
                    evaluate_cache(mx, g.cache)
                else:
                    g.cache.clear()
                    g.cache = None
            mx.synchronize()
            check()
            compact_ms += ms()-t
        def finish(s):
            completion[s.job.name] = ms()-begin
            s.release()
            mx.synchronize()
            check()
        def advance(g):
            t = ms()
            ids = forward(runner, g)
            steps.append(dict(width=len(ids), ms=ms()-t))
            check()
            return ids
        grouped_decode(states, groups, runner.stop_ids, advance, shrink, finish)
        mx.synchronize()
        decode_ms = ms()-start
        result = dict(mode=mode, partition=partition, decision=decision,
                      prefill_ms=prefill_ms, plan_ms=plan_ms, merge_ms=merge_ms,
                      compact_ms=compact_ms, decode_ms=decode_ms,
                      end_to_end_ms=prefill_ms+decode_ms,
                      forward_calls=len(steps), predicted_rows=sum(x["width"] for x in steps),
                      peak_kv_bytes=peak, peak_prefill_active_bytes=prefill_peak,
                      peak_decode_active_bytes=mx.get_peak_memory(), steps=steps,
                      records={s.job.name: dict(tokens=s.produced, finish=s.finish,
                                 input_tokens=s.input_tokens,
                                 answer=runner.tokenizer.decode(s.produced, skip_special_tokens=True).strip(),
                                 latency_ms=completion[s.job.name]) for s in states})
        print(f"  decode {decode_ms:.1f} ms | total {result['end_to_end_ms']:.1f} ms | "
              f"forwards {len(steps)} | peak KV {mib(peak)} MiB", flush=True)
        return result
    finally:
        cleanup(runner, states, groups)


def self_test():
    mb = MIB
    a = Cost((330,), 20, 0, 64*mb, 64)
    b = Cost((1500,), 26, 0, 192*mb, 64)
    ss = Cost((330,330), 22, 40, 150*mb, 64)
    sl = Cost((330,1500), 43, 200, 420*mb, 64)
    ll = Cost((1500,1500), 34, 90, 720*mb, 64)
    costs = [a,b,ss,sl,ll]
    assert nearest(costs, [335]) == a
    assert nearest(costs, [700]) is None
    assert quote_pair(a,a,ss,2,2)["eligible"] is False
    assert quote_pair(a,a,ss,63,63)["eligible"] is True
    assert quote_pair(a,b,sl,63,63)["eligible"] is False
    assert quote_pair(a,a,ss,65,65) is None
    groups, report = plan_partition([330,1500,330],[64,64,64],costs,1024*mb)
    assert groups == ((0,2),(1,))
    assert report["estimated_saving_ms"] > 0
    groups, _ = plan_partition([1500,1500],[64,64],costs,600*mb)
    assert groups == ((0,),(1,))
    groups, _ = plan_partition([1500,1500],[64,64],costs,1024*mb)
    assert groups == ((0,1),)
    try:
        plan_partition([330],[64],costs,1)
    except ValueError:
        pass
    else:
        raise AssertionError("Budget failure not detected")
    try:
        plan_partition([700],[64],costs,1024*mb)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-coverage shape not detected")
    print("Cost lookup, amortization, exact matching, budget and coverage checks passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    p.add_argument("--repeats", type=int, default=1, help="Calibration repetitions and validation trials; use 3 for balanced order")
    p.add_argument("--steps", type=int, default=64, help="Forced forward steps per calibration configuration")
    p.add_argument("--budget-mib", type=int, default=1280)
    p.add_argument("--workload", choices=["mixed","short","long"], default="mixed")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.image.is_file() or args.repeats < 1 or not 16 <= args.steps <= 256 or args.budget_mib <= 0:
        p.error("Provide receipt.png, positive repeats/budget and 16..256 steps")
    from PIL import Image
    from bench import trim
    budget = args.budget_mib*MIB
    with TemporaryDirectory(prefix="northbench-cost-") as tmp:
        short = Path(tmp)/"small.png"
        with Image.open(args.image) as image:
            trim(image.convert("RGB")).save(short)
        # Different prompts in calibration vs evaluation; actual token lengths
        # must stay within the measured shape neighborhood (checked by planner).
        prompt = "Transcribe all the visible text on this receipt and explain the charges."
        fixture = {"S": short, "L": args.image}
        shapes = ["S","L","SS","SL","LL"]
        runner = Runner()
        print("Versions:", version("mlx"), version("mlx-vlm"), flush=True)

        # Warm the model and batch kernels with an unmeasured short pair.
        warm_jobs = [Job("warm"+str(i), short, prompt, "") for i in range(2)]
        print("\n=== WARMUP (not recorded) ===")
        calibrate(runner, warm_jobs, 3, budget)

        raw = {shape: [] for shape in shapes}
        started = ms()
        for k in range(args.repeats):
            order = shapes[k%len(shapes):]+shapes[:k%len(shapes)]
            if k%2: order.reverse()
            for shape in order:
                print(f"\n=== CALIBRATION {k+1}/{args.repeats}: {shape} ===", flush=True)
                jobs = [Job(f"cal-{shape}-{i}",fixture[c],prompt,"") for i,c in enumerate(shape)]
                sample, timings = calibrate(runner,jobs,args.steps,budget)
                raw[shape].append(dict(cost=asdict(sample), tick_samples_ms=timings))
                print(f"  tick {sample.tick_ms:.2f} ms | merge {sample.merge_ms:.2f} ms | "
                      f"KV peak {mib(sample.peak_bytes)} MiB", flush=True)
        costs = []
        for shape, records in raw.items():
            xs = [r["cost"] for r in records]
            lengths = tuple(xs[0]["lengths"])
            if any(tuple(x["lengths"]) != lengths for x in xs):
                raise RuntimeError("Unstable calibration token lengths")
            costs.append(Cost(lengths, median(x["tick_ms"] for x in xs),
                              median(x["merge_ms"] for x in xs),
                              max(x["peak_bytes"] for x in xs), args.steps))
        calibration_ms = ms()-started
        print("\n=== MEASURED COST TABLE ===")
        for shape,c in zip(shapes,costs):
            print(f"  {shape:2} {str(c.lengths):14} tick {c.tick_ms:7.2f} ms "
                  f"| merge {c.merge_ms:7.2f} ms | KV {mib(c.peak_bytes):7.2f} MiB")
        print(f"  Offline calibration: {calibration_ms/1000:.1f} s")

        # Hold out naturally generated tasks; caps are upper bounds only.
        jobs = [
            Job("A",args.image,QUESTION,"135.60"),
            Job("B",short,"List each item and its price, subtotal, tax and total as JSON.",""),
            Job("C",args.image,"Transcribe all visible text on the receipt, line by line.",""),
            Job("D",short,"Explain the receipt and how the total is calculated.",""),
        ]
        caps = [min(16,args.steps),args.steps+1,args.steps+1,args.steps+1]
        if args.workload == "short":
            # All tasks return compact answers; a generous cap is deliberately
            # not a promise of long output. Test the cap-based assumption.
            jobs = [Job("A",args.image,QUESTION,"135.60"),
                    Job("B",short,"What is the tripod price? Return only the number with two decimals.","48.00"),
                    Job("C",args.image,QUESTION,"135.60"),
                    Job("D",short,"What is the lens price? Return only the number with two decimals.","72.00")]
            caps = [min(32,args.steps+1)]*4
        elif args.workload == "long":
            jobs[0] = Job("A",args.image,"Explain the receipt, listing the items, prices and taxes.","")
            caps = [args.steps+1]*4
        modes = ["solo","heuristic","cost"]
        trials = []
        passed = True
        for k in range(args.repeats):
            order = modes[k%3:]+modes[:k%3]
            print(f"\n=== VALIDATION {k+1}/{args.repeats}: {' -> '.join(order)} ===")
            runs = {mode: validate(runner,jobs,caps,mode,costs,budget) for mode in order}
            reference = runs["solo"]["records"]
            parity = {mode: all((r["records"][j.name]["tokens"],r["records"][j.name]["finish"])
                                == (reference[j.name]["tokens"],reference[j.name]["finish"])
                                for j in jobs) for mode,r in runs.items()}
            known_jobs = [j for j in jobs if j.expected]
            known = (all(r["records"][j.name]["answer"] == j.expected
                         for r in runs.values() for j in known_jobs) if known_jobs else None)
            passed &= all(parity.values()) and known is not False
            trials.append(dict(order=order,modes=runs,token_parity=parity,known_correct=known))
            print("  Exact greedy token / finish parity:",parity,"known answer:",known)
        summary = {}
        print("\n=== MEDIAN VALIDATION RESULTS ===")
        for mode in modes:
            records = [x["modes"][mode] for x in trials]
            summary[mode] = {key: median(r[key] for r in records)
                             for key in ("decode_ms","end_to_end_ms","forward_calls","peak_kv_bytes",
                                         "merge_ms","plan_ms","predicted_rows")}
            s = summary[mode]
            print(f"  {mode:10} decode {s['decode_ms']:8.1f} ms | total {s['end_to_end_ms']:8.1f} ms "
                  f"| forwards {s['forward_calls']:4.0f} | KV {mib(s['peak_kv_bytes']):.2f} MiB")
        print("  Cost policy decode speedup vs heuristic:",
              round(summary["heuristic"]["decode_ms"]/summary["cost"]["decode_ms"],3),"x")
        print("  Cost policy decode speedup vs solo:",
              round(summary["solo"]["decode_ms"]/summary["cost"]["decode_ms"],3),"x")
        print("  Correctness gate:",passed)
        if args.repeats < 3:
            print("  PRELIMINARY: use --repeats 3 before making speed claims.")
        print("  Cap-based cost estimates are not actual output-length predictions.")
        path = Path("results")/f"cost-{time_ns()}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(model=MODEL,platform=platform.platform(),
            mlx=version("mlx"),mlx_vlm=version("mlx-vlm"),budget_bytes=budget,
            steps=args.steps,workload=args.workload,caps=caps,calibration_ms=calibration_ms,
            costs=[asdict(c) for c in costs],raw_calibration=raw,
            trials=trials,summary=summary,all_checks_pass=passed),indent=2,allow_nan=False))
        print("Results:",path)
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
