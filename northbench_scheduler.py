"""NorthBench 07: memory-aware group admission and shared-model decoding.

Run alongside the previous NorthBench scripts and receipt.png. Profiles are
measured once outside the benchmark using full-cap continuations. The scheduler
admits FIFO groups, including their cache-merge overlap, and runs one decoding
tick per admitted group. It can admit more groups as others drain.

The bound covers exposed KV tensor extents at checked operation boundaries,
not allocator scratch space, total unified memory, or every GPU allocation.
This is an experimental profiled scheduler for known request shapes, not a
production OOM guarantee or continuous insertion into an existing GPU batch.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

from northbench_decode import MODEL
from northbench_requests import Job, Request, Runner, MIB, cache_size, mib
from northbench_batch import evaluate_cache, merge_caches, state_size
from northbench_adaptive import plan_groups


@dataclass(frozen=True)
class Profile:
    # startup includes independently prepared and merged caches coexisting
    startup_bytes: int
    running_bytes: int
    measured_prep_peak: int
    measured_decode_peak: int
    input_tokens: tuple[int, ...]

    def __post_init__(self):
        if not (0 < self.running_bytes <= self.startup_bytes):
            raise ValueError("Invalid startup/running reservation")


@dataclass
class Spec:
    jobs: list[Job]
    caps: list[int]
    profile: Profile

    @property
    def names(self):
        return [j.name for j in self.jobs]


@dataclass
class Live:
    spec: Spec
    runtime: object
    reserved: int


class GPUGroup:
    """One independently prefilled cohort, owned by exactly one batch cache."""
    def __init__(self, runner, jobs, caps, stop_ids, now, expected_lengths=None):
        self.runner = runner
        self.jobs = jobs
        self.caps = caps
        self.stop_ids = stop_ids
        self.now = now
        self.expected_lengths = expected_lengths
        self.rows = []
        self.states = []
        self.layers = None
        self.first_times = {}
        self.finish_times = {}
        self.calls = 0
        self.predictions = 0
        self.merge_ms = 0.0

    @property
    def alive(self):
        return bool(self.rows)

    def size(self):
        independent = state_size(self.states)
        shared = 0 if self.layers is None else cache_size(self.layers)
        if independent is None or shared is None:
            raise RuntimeError("Unknown KV representation")
        return independent + shared

    def prepare(self, check):
        mx = self.runner.mx
        for i, (job, cap) in enumerate(zip(self.jobs, self.caps)):
            state = self.runner.prefill(job, cap)
            self.rows.append(state)
            self.states.append(state)
            if self.expected_lengths is not None and state.input_tokens != self.expected_lengths[i]:
                raise RuntimeError(f"Request {job.name} changed input shape; recalibrate reservation")
            self.first_times[job.name] = self.now()
            check("prefill")
        if len(self.rows) > 1:
            t = perf_counter()
            self.layers = merge_caches(self.runner, self.rows)
            # Original plus merged arrays are both still retained here.
            check("merge_overlap")
            for state in self.rows:
                state.cache = None
            mx.synchronize()
            self.merge_ms = (perf_counter() - t) * 1000
            check("merge_released")

    def tick(self, check):
        mx = self.runner.mx
        survivors = []
        finished = []
        for i, state in enumerate(self.rows):
            if state.pending in self.stop_ids:
                state.finish = "eos"
            else:
                state.produced.append(state.pending)
                if len(state.produced) >= state.limit:
                    state.finish = "max_tokens"
            if state.finish is None:
                survivors.append(i)
            else:
                finished.append(state)
        if finished:
            if self.layers is not None:
                if survivors:
                    indices = mx.array(survivors, dtype=mx.int32)
                    for layer in self.layers:
                        layer.filter(indices)
                        if int(layer.keys.shape[0]) != len(survivors):
                            raise RuntimeError("Batch compaction misaligned cache rows")
                    evaluate_cache(mx, self.layers)
                else:
                    self.layers.clear()
                    self.layers = None
            self.rows = [self.rows[i] for i in survivors]
            for state in finished:
                state.release()
                self.finish_times[state.job.name] = self.now()
            mx.synchronize()
            check("compact")
        if self.rows:
            width = len(self.rows)
            if self.layers is None:
                if width != 1:
                    raise RuntimeError("Unmerged multi-request group")
                tokens = [self.runner.advance(self.rows[0])]
            else:
                inputs = mx.array([[r.pending] for r in self.rows], dtype=mx.int32)
                deltas = mx.concatenate([r.rope_deltas.reshape(1, 1) for r in self.rows], axis=0)
                output = self.runner.lm(inputs, cache=self.layers, rope_deltas=deltas,
                                        logits_to_keep=1)
                if tuple(output.logits.shape[:2]) != (width, 1):
                    raise RuntimeError(f"Unexpected logits shape: {output.logits.shape}")
                tokens = mx.argmax(output.logits[:, -1, :], axis=-1).tolist()
                del output
                mx.synchronize()
            if len(tokens) != width:
                raise RuntimeError("Prediction count did not match group rows")
            for state, token in zip(self.rows, tokens):
                state.pending = int(token)
            self.calls += 1
            self.predictions += width
            check("decode")
        return finished

    def records(self):
        if self.alive or any(s.finish is None for s in self.states):
            raise RuntimeError("Cannot report an unfinished group")
        return {
            s.job.name: dict(token_ids=list(s.produced), finish=s.finish,
                             answer=self.runner.tokenizer.decode(s.produced,
                             skip_special_tokens=True).strip(),
                             first_prediction_ms=self.first_times[s.job.name],
                             completed_ms=self.finish_times[s.job.name],
                             input_tokens=s.input_tokens)
            for s in self.states
        }

    def close(self):
        if self.layers is not None:
            self.layers.clear()
            self.layers = None
        for state in self.states:
            state.cache = None
            state.rope_deltas = None
        self.rows.clear()
        self.runner.mx.synchronize()


def profile_group(runner, jobs, caps, headroom_mib):
    """Force continuation to the full cap; generation content is not used."""
    mx = runner.mx
    mx.clear_cache()
    group = GPUGroup(runner, jobs, caps, set(), lambda: 0.0)
    prep_peak = decode_peak = 0
    phase = "prepare"
    print("  Calibrate profile:", [j.name for j in jobs], "caps", caps)

    def check(operation):
        nonlocal prep_peak, decode_peak
        if phase == "prepare":
            prep_peak = max(prep_peak, group.size())
        else:
            decode_peak = max(decode_peak, group.size())

    def reserve(n):
        # Round to MiB, then leave fixed additive headroom. Profile mismatches
        # abort safely from the scheduler, rather than silently oversubscribing.
        return (ceil(n / MIB) + headroom_mib) * MIB

    try:
        group.prepare(check)
        lengths = tuple(s.input_tokens for s in group.states)
        phase = "decode"
        check("ready")
        while group.alive:
            group.tick(check)
        profile = Profile(reserve(max(prep_peak, decode_peak)), reserve(decode_peak),
                          prep_peak, decode_peak, lengths)
        print(f"    start {mib(profile.startup_bytes)}, run {mib(profile.running_bytes)} "
              f"(measured prep {mib(prep_peak)}, decode {mib(decode_peak)})")
        return profile
    finally:
        group.close()
        mx.clear_cache()


def schedule(specs, capacity, build, stop_ids, verbose=True):
    """FIFO admission of groups, then one tick per active group.

    Used unchanged with fake runtimes in --self-test. All jobs arrive at zero.
    """
    specs = list(specs)
    if not specs:
        raise ValueError("No requests")
    names = [name for spec in specs for name in spec.names]
    if len(set(names)) != len(names):
        raise ValueError("Request names must be unique")
    for spec in specs:
        if spec.profile.startup_bytes > capacity:
            raise ValueError(f"{spec.names} cannot fit: needs {mib(spec.profile.startup_bytes)}")
    waiting = deque(specs)
    active = []
    events = []
    records = {}
    deferred = set()
    defer_groups = set()
    peak_reserved = peak_kv = peak_retained = peak_active = 0
    forward_calls = row_predictions = 0
    merge_ms = 0.0
    start = perf_counter()
    def now():
        return (perf_counter() - start) * 1000

    def reserved():
        return sum(item.reserved for item in active)

    def check(operation, item=None):
        nonlocal peak_reserved, peak_kv, peak_retained, peak_active
        total = 0
        for entry in active:
            actual = entry.runtime.size()
            if actual > entry.reserved:
                raise RuntimeError(f"PROFILE MISS for {entry.spec.names} at {operation}: "
                                   f"{mib(actual)} > {mib(entry.reserved)}. "
                                   "Increase --headroom-mib and rerun.")
            total += actual
        reservation = reserved()
        if not (0 <= total <= reservation <= capacity):
            raise RuntimeError("KV reservation invariant violated")
        peak_reserved = max(peak_reserved, reservation)
        peak_kv = max(peak_kv, total)
        if operation != "merge_overlap":
            peak_retained = max(peak_retained, total)
        live_count = sum(len(entry.runtime.rows) for entry in active)
        peak_active = max(peak_active, live_count)
        if operation != "decode":
            event = dict(operation=operation, names=item.spec.names if item else [],
                         elapsed_ms=round(now(), 2), reserved_bytes=reservation,
                         kv_bytes=total, active_requests=live_count,
                         waiting_requests=sum(len(s.jobs) for s in waiting))
            events.append(event)
            if verbose and operation in ("admit", "defer", "ready", "release"):
                print(f"  {operation.upper():7} {event['names']}: "
                      f"reserved {mib(reservation)} / {mib(capacity)}, KV {mib(total)}")
        return total

    def boundary(item):
        return lambda operation: check(operation, item)

    try:
        while waiting or active:
            while waiting:
                spec = waiting[0]
                if reserved() + spec.profile.startup_bytes > capacity:
                    key = tuple(spec.names)
                    if key not in defer_groups:
                        defer_groups.add(key)
                        deferred.update(spec.names)
                        # Record head-of-line deferral; remaining requests also
                        # wait, but are not counted as explicitly blocked yet.
                        events.append(dict(operation="defer", names=spec.names,
                                           elapsed_ms=round(now(), 2),
                                           reserved_bytes=reserved(),
                                           needed_bytes=spec.profile.startup_bytes))
                        if verbose:
                            print(f"  DEFER   {spec.names}: needs {mib(spec.profile.startup_bytes)}, "
                                  f"free {mib(capacity-reserved())}")
                    break
                waiting.popleft()
                admitted_ms = now()
                runtime = build(spec, stop_ids, now)
                item = Live(spec, runtime, spec.profile.startup_bytes)
                active.append(item)
                check("admit", item)
                runtime.prepare(boundary(item))
                item.reserved = spec.profile.running_bytes
                check("ready", item)
                # Record the actual per-row admission timestamp. Group
                # prefill timing remains separate in first_prediction_ms.
                for name in spec.names:
                    records[name] = dict(admitted_ms=admitted_ms)
                merge_ms += runtime.merge_ms

            if not active and waiting:
                raise RuntimeError("Scheduler deadlock despite startup preflight")
            for item in list(active):
                item.runtime.tick(boundary(item))
                if not item.runtime.alive:
                    for name, record in item.runtime.records().items():
                        records[name].update(record)
                    forward_calls += item.runtime.calls
                    row_predictions += item.runtime.predictions
                    item.runtime.close()
                    active.remove(item)
                    check("release", item)
        elapsed = now()
        return dict(elapsed_ms=elapsed, capacity_bytes=capacity,
                    peak_reserved_bytes=peak_reserved, peak_kv_with_overlap_bytes=peak_kv,
                    peak_retained_kv_bytes=peak_retained, peak_live_requests=peak_active,
                    explicitly_deferred_requests=len(deferred), forward_calls=forward_calls,
                    row_predictions=row_predictions, merge_ms=merge_ms,
                    records=records, events=events,
                    budget_respected=peak_kv <= capacity and peak_reserved <= capacity)
    finally:
        for item in active:
            item.runtime.close()


def split_to_fit(specs, capacity, individual_profiles):
    """If a planned batch cannot ever fit, fall back to singletons.
    Running groups never grow or merge with newly admitted requests.
    """
    result = []
    for spec in specs:
        if len(spec.jobs) > 1 and spec.profile.startup_bytes > capacity:
            print("  Split oversized batch", spec.names)
            for job, cap in zip(spec.jobs, spec.caps):
                # Instance names are e.g. B2; immutable template key is
                # stored as the prompt and cap, not actual output content.
                result.append(Spec([job], [cap], individual_profiles[(job.prompt, cap)]))
        else:
            result.append(spec)
    return result


def run_benchmark(runner, label, specs, capacity):
    mx = runner.mx
    mx.clear_cache()
    mx.synchronize()
    mx.reset_peak_memory()
    print(f"\n--- {label.upper()} | {mib(capacity)} ---")
    result = schedule(specs, capacity,
                      lambda s, stop, now: GPUGroup(runner, s.jobs, s.caps, stop, now,
                                                    s.profile.input_tokens),
                      runner.stop_ids)
    mx.synchronize()
    result["peak_mlx_active_bytes"] = mx.get_peak_memory()
    mx.clear_cache()
    print(f"  elapsed {result['elapsed_ms']:.1f} ms | forwards {result['forward_calls']} "
          f"| rows predicted {result['row_predictions']}")
    print(f"  peak KV incl. explicit merge overlap {mib(result['peak_kv_with_overlap_bytes'])}")
    print(f"  peak retained KV {mib(result['peak_retained_kv_bytes'])}, "
          f"reserved {mib(result['peak_reserved_bytes'])}")
    print(f"  peak MLX active {mib(result['peak_mlx_active_bytes'])} | "
          f"peak live {result['peak_live_requests']} | "
          f"explicitly deferred {result['explicitly_deferred_requests']}")
    for name, record in result["records"].items():
        print(f"  {name}: wait {record['admitted_ms']:.1f} ms | "
              f"first {record['first_prediction_ms']:.1f} ms | "
              f"done {record['completed_ms']:.1f} ms | {len(record['token_ids'])} tokens")
    print("KV budget respected at checked boundaries:", result["budget_respected"])
    return result


def self_test():
    # Synthetic backend exercises the same coordinator, including overlap,
    # deferred admission, reservation downgrade, release, and a profile miss.
    jobs = [Job(n, Path("fake"), n, "") for n in "ABCDEF"]
    p_big = Profile(8, 8, 6, 7, (20,))
    p_pair = Profile(6, 4, 6, 4, (4, 4))
    p_small = Profile(3, 3, 3, 3, (4,))
    specs = [Spec([jobs[0]], [3], p_big),
             Spec(jobs[1:3], [3, 3], p_pair),
             Spec([jobs[3]], [3], p_small)]
    closed = []

    class Fake:
        def __init__(self, spec, now, bad=False):
            self.spec, self.now = spec, now
            self.rows = []
            self.n = 0
            self.calls = self.predictions = 0
            self.merge_ms = 0.0
            self.bad = bad
        @property
        def alive(self):
            return bool(self.rows)
        def size(self):
            return self.n
        def prepare(self, check):
            self.rows = self.spec.names[:]
            self.n = self.spec.profile.startup_bytes + int(self.bad)
            check("merge_overlap")
            self.n = self.spec.profile.running_bytes
            check("merge_released")
        def tick(self, check):
            self.calls += 1
            self.predictions += len(self.rows)
            self.rows = []
            self.n = 0
            check("compact")
        def records(self):
            return {name: dict(token_ids=[1], finish="eos") for name in self.spec.names}
        def close(self):
            closed.extend(self.spec.names)
            self.rows = []
            self.n = 0

    r = schedule(specs, 8, lambda s, _, n: Fake(s, n), {99}, verbose=False)
    assert r["budget_respected"] and r["peak_reserved_bytes"] == 8
    assert r["peak_kv_with_overlap_bytes"] == 8 and set(r["records"]) == set("ABCD")
    assert r["explicitly_deferred_requests"] == 2
    # B/C release startup reservation down to 4, then D (3) fits in capacity 8.
    assert r["peak_live_requests"] == 3
    assert r["forward_calls"] == 3 and r["row_predictions"] == 4
    assert sorted(closed) == list("ABCD")
    try:
        schedule(specs, 7, lambda s, _, n: Fake(s, n), {99}, verbose=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Impossible request accepted")
    try:
        schedule(specs, 8, lambda s, _, n: Fake(s, n, True), {99}, verbose=False)
    except RuntimeError as exc:
        assert "PROFILE MISS" in str(exc)
    else:
        raise AssertionError("Profile overrun not detected")
    # A batch that is too large in isolation is split into valid singletons.
    split = split_to_fit([specs[1]], 4, {(j.prompt, 3): p_small for j in jobs})
    assert [s.names for s in split] == [["B"], ["C"]]
    print("PASS: FIFO deferral, startup overlap checks, reservation downgrade, "
          "admission while other groups are runnable, release, oversized batch fallback, profile misses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    parser.add_argument("--budget-mib", type=int, default=220)
    parser.add_argument("--headroom-mib", type=int, default=8)
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if (not args.image.is_file() or args.budget_mib < 1 or args.copies < 1
            or args.max_tokens < 1 or args.headroom_mib < 0 or args.runs < 1):
        parser.error("Use an existing receipt image and positive budget, caps, copies and runs.")
    from PIL import Image
    from bench import trim
    with TemporaryDirectory() as tmp:
        cropped = Path(tmp) / "small_fixture.png"
        with Image.open(args.image) as image:
            trim(image.convert("RGB")).save(cropped)
        templates = [
            Job("A", args.image, "Transcribe all visible text on the receipt, line by line.", ""),
            Job("B", cropped, "List the items, their individual prices, and the final total in JSON.", ""),
            Job("C", cropped, "Describe the receipt and explain how the total is calculated.", ""),
        ]
        cap = args.max_tokens
        runner = Runner()
        versions = dict(mlx=version("mlx"), mlx_vlm=version("mlx-vlm"))
        print("Versions:", versions)
        t = perf_counter()
        print("\n--- OFFLINE SHAPE CALIBRATION (not timed as inference) ---")
        individual = {}
        ready = []
        for job in templates:
            p = profile_group(runner, [job], [cap], args.headroom_mib)
            individual[(job.prompt, cap)] = p
            ready.append(Request(job, 0, cap, input_tokens=p.input_tokens[0]))
        # Use the same adaptive policy that was tested in milestone 06.
        plans = plan_groups(ready)
        profile_by_name = {(r.job.name,): individual[(r.job.prompt, cap)] for r in ready}
        for group in plans:
            jobs = [r.job for r in group.rows]
            key = tuple(j.name for j in jobs)
            if len(key) > 1:
                profile_by_name[key] = profile_group(runner, jobs, [cap]*len(jobs), args.headroom_mib)
        calibration_ms = (perf_counter() - t) * 1000

        def instantiate(adaptive):
            specs = []
            partitions = [[r] for r in ready] if not adaptive else [g.rows for g in plans]
            # Each three-request window has the same known input shape family.
            # New groups are admitted as others finish, rather than waiting
            # until an entire fixed wave of requests completes.
            for copy in range(1, args.copies + 1):
                for group in partitions:
                    key = tuple(r.job.name for r in group)
                    jobs = [Job(f"{r.job.name}{copy}", r.job.image, r.job.prompt, r.job.expected)
                            for r in group]
                    specs.append(Spec(jobs, [cap]*len(jobs), profile_by_name[key]))
            return specs

        solo = instantiate(False)
        adaptive = instantiate(True)
        tight = args.budget_mib * MIB
        minimum = max(s.profile.startup_bytes for s in solo)
        if tight < minimum:
            parser.error(f"Budget cannot fit the largest singleton. Use at least --budget-mib {ceil(minimum/MIB)}")
        limited = split_to_fit(adaptive, tight, individual)
        roomy = sum(s.profile.startup_bytes for s in adaptive)
        configs = dict(tight_solo=(solo, tight), tight_adaptive=(limited, tight),
                       roomy_adaptive=(adaptive, roomy))
        print("Calibration time (excluded from benchmark):", round(calibration_ms, 1), "ms")
        print("Adaptive template groups:", [tuple(r.job.name for r in g.rows) for g in plans])
        print("Requests per run:", 3*args.copies)
        modes = list(configs)
        trials = []
        success = True
        for i in range(args.runs):
            offset = i % len(modes)
            order = modes[offset:] + modes[:offset]
            print(f"\n=== TRIAL {i+1}/{args.runs} ===")
            results = {mode: run_benchmark(runner, mode, *configs[mode]) for mode in order}
            base = results["tight_solo"]["records"]
            parity = {}
            for mode in modes:
                records = results[mode]["records"]
                parity[mode] = set(base) == set(records) and all(
                    (base[name]["token_ids"], base[name]["finish"]) ==
                    (records[name]["token_ids"], records[name]["finish"])
                    for name in base
                )
            passed = all(parity.values()) and all(r["budget_respected"] for r in results.values())
            success = success and passed
            trials.append(dict(order=order, parity=parity, modes=results))
            print("Token and finish parity:", parity)
        print("\n--- SUMMARY (median across runs) ---")
        summary = {}
        for mode in modes:
            r = summary[mode] = {key: median(t["modes"][mode][key] for t in trials)
                                 for key in ("elapsed_ms", "peak_kv_with_overlap_bytes",
                                             "peak_retained_kv_bytes", "peak_reserved_bytes",
                                             "forward_calls", "explicitly_deferred_requests")}
            print(f"  {mode:16} elapsed {r['elapsed_ms']:.1f} ms | "
                  f"peak KV incl. overlap {mib(r['peak_kv_with_overlap_bytes'])} | "
                  f"forwards {r['forward_calls']:.0f} | deferred {r['explicitly_deferred_requests']:.0f}")
        print("All parity and boundary budget checks passed:", success)
        if args.runs < 3:
            print("Timing is preliminary; use --runs 3 for a balanced order comparison.")
        path = Path("results") / f"scheduler-{time_ns()}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(model=MODEL, versions=versions,
                                        copies=args.copies, cap=cap,
                                        calibration_ms=calibration_ms,
                                        headroom_mib=args.headroom_mib,
                                        profiles={"+".join(k): vars(v) for k,v in profile_by_name.items()},
                                        trials=trials, summary=summary,
                                        all_checks_pass=success), indent=2))
        print("Results:", path)
        return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
