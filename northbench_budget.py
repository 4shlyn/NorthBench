"""NorthBench 04: memory-budgeted admission + round-robin decoding.

Run beside northbench_requests.py, northbench_decode.py, bench.py, receipt.png.
Calibration exercises the full permitted decode length for each fixture.
The budget constrains reserved resident KV tensor bytes; it excludes model
weights, temporary tensors and allocator buffers. MLX peak active memory
is measured separately. This is a calibrated scheduler experiment, not a
general hard GPU/OS memory guarantee.
"""
import argparse
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns
from types import SimpleNamespace

from northbench_decode import QUESTION
from northbench_requests import Job, Request, Runner, MIB, cache_size, mib


@dataclass
class Budget:
    capacity: int
    reservations: dict[str, int] = field(default_factory=dict)
    peak: int = 0

    @property
    def used(self):
        return sum(self.reservations.values())

    def acquire(self, name, amount):
        if amount <= 0 or name in self.reservations:
            raise ValueError("Invalid or duplicate reservation")
        if amount > self.capacity:
            raise ValueError(f"{name} cannot fit by itself: requires {mib(amount)}")
        if self.used + amount > self.capacity:
            return False
        self.reservations[name] = amount
        self.peak = max(self.peak, self.used)
        return True

    def release(self, name):
        del self.reservations[name]


def check_resident(running, budget):
    total = 0
    for name, state in running.items():
        size = cache_size(state.cache)
        if size is None:
            raise RuntimeError(f"{name}: cannot account for cache tensors")
        if size > budget.reservations[name]:
            raise RuntimeError(
                f"{name} exceeded its calibrated reservation "
                f"({mib(size)} > {mib(budget.reservations[name])}); "
                "aborting this run, recalibrate before retrying."
            )
        total += size
    if total > budget.capacity:
        raise RuntimeError("Observed KV cache exceeded budget")
    return total


def schedule(jobs, reservations, capacity, limit, runner, verbose=True):
    """FIFO admission, then one decode step per runnable request.

    All jobs arrive at time zero. The GPU forward passes remain serialized.
    Cache objects/positional state live in each Request from milestone 03.
    """
    names = [job.name for job in jobs]
    if len(names) != len(set(names)):
        raise ValueError("Request names must be unique")
    for name in names:
        if not (0 < reservations[name] <= capacity):
            raise ValueError(f"{name} needs {mib(reservations[name])}; "
                             f"budget is {mib(capacity)}. Raise the budget.")
    budget = Budget(capacity)
    waiting = deque(jobs)
    ready = deque()
    running = {}
    records = {}
    deferred = set()
    events = []
    peak_cache = 0
    peak_live = 0
    start = perf_counter()

    def elapsed():
        return (perf_counter() - start) * 1000

    def event(kind, name):
        nonlocal peak_cache, peak_live
        resident = check_resident(running, budget)
        peak_cache = max(peak_cache, resident)
        peak_live = max(peak_live, len(running))
        entry = dict(event=kind, request=name, t_ms=round(elapsed(), 2),
                     reserved_bytes=budget.used, resident_bytes=resident,
                     active_requests=len(running), waiting=len(waiting))
        events.append(entry)
        if verbose and kind in ("admit", "defer", "prefill", "release"):
            print(f"  {kind.upper():7} {name}: reserved {mib(budget.used)} / "
                  f"{mib(capacity)}, resident {mib(resident)}")

    try:
        while waiting or ready:
            # Reserve before materializing a new request's cache.
            while waiting:
                job = waiting[0]
                if not budget.acquire(job.name, reservations[job.name]):
                    if job.name not in deferred:
                        deferred.add(job.name)
                        event("defer", job.name)
                    break
                waiting.popleft()
                rec = records[job.name] = {"queue_ms": elapsed()}
                event("admit", job.name)
                state = runner.prefill(job, limit)
                running[job.name] = state
                ready.append(job.name)
                rec["first_prediction_ms"] = elapsed()
                rec["prompt_tokens"] = state.input_tokens
                event("prefill", job.name)

            if not ready:
                if waiting:
                    raise RuntimeError("Scheduler stalled with waiting requests")
                break

            name = ready.popleft()
            state = running[name]
            state.step(runner.advance, runner.stop_ids)
            event("decode", name)
            if state.finish is None:
                ready.append(name)
                continue

            record = records[name]
            record.update(
                token_ids=list(state.produced),
                finish=state.finish,
                completed_ms=elapsed(),
                answer=runner.tokenizer.decode(
                    state.produced, skip_special_tokens=True
                ).strip(),
                peak_request_cache_bytes=state.peak_cache_bytes,
            )
            state.release()
            del running[name]
            budget.release(name)
            event("release", name)
    finally:
        # Drop owned caches even if a callback or reservation check fails.
        for state in running.values():
            if state.finish is None:
                state.finish = "aborted"
            state.release()
        running.clear()
        budget.reservations.clear()

    return dict(
        records=records, events=events,
        budget_bytes=capacity, peak_reserved_bytes=budget.peak,
        peak_resident_kv_bytes=peak_cache, peak_live_requests=peak_live,
        deferred_count=len(deferred), elapsed_ms=elapsed(),
    )


def calibrate(runner, jobs, limit, headroom_mib):
    """Exercise every fixture up to the decode cap, regardless of predicted EOS.

    Generation lengths can vary. The extra steps here establish a measured
    allocation envelope for the fixed model, fixture, and output-token cap.
    """
    estimates = {}
    print("\n--- CALIBRATION (full decode cap) ---")
    for job in jobs:
        state = runner.prefill(job, limit)
        peak = cache_size(state.cache)
        try:
            if peak is None:
                raise RuntimeError("Cannot measure this cache representation")
            for _ in range(limit):
                state.pending = runner.advance(state)
                size = cache_size(state.cache)
                if size is None:
                    raise RuntimeError("Cannot measure this cache representation")
                peak = max(peak, size)
            estimates[job.name] = ((peak + MIB - 1) // MIB + headroom_mib) * MIB
            print(f"  {job.name}: measured max {mib(peak)}, "
                  f"reservation {mib(estimates[job.name])}")
        finally:
            state.finish = "calibration"
            state.release()
            runner.mx.synchronize()
            runner.mx.clear_cache()
    return estimates


def run_budget(runner, jobs, reservations, capacity, limit, label):
    mx = runner.mx
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    runner.report_memory("before " + label)
    print(f"\n--- {label.upper()} ({mib(capacity)} KV budget) ---")
    result = schedule(jobs, reservations, capacity, limit, runner)
    mx.synchronize()
    result.update(label=label, mlx_peak_active_bytes=mx.get_peak_memory(),
                  mlx_end_active_bytes=mx.get_active_memory(),
                  mlx_end_allocator_cache_bytes=mx.get_cache_memory())
    print(f"  peak resident KV: {mib(result['peak_resident_kv_bytes'])}")
    print(f"  peak reservation: {mib(result['peak_reserved_bytes'])}")
    print(f"  peak MLX active:  {mib(result['mlx_peak_active_bytes'])}")
    print(f"  peak live requests: {result['peak_live_requests']}")
    print(f"  requests deferred: {result['deferred_count']}")
    print(f"  elapsed: {result['elapsed_ms']:.1f} ms")
    for name, r in result["records"].items():
        print(f"  {name}: waited {r['queue_ms']:.1f} ms, "
              f"first prediction {r['first_prediction_ms']:.1f} ms, "
              f"completed {r['completed_ms']:.1f} ms, answer {r['answer']!r}")
    return result


def self_test():
    class FakeRunner:
        stop_ids = {99}
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids))
        def prefill(self, job, limit):
            # Use the same Request class and cache_size path as the real run.
            layer = SimpleNamespace(keys=SimpleNamespace(nbytes=10),
                                    values=SimpleNamespace(nbytes=10))
            return Request(job, 10, limit, cache=[layer],
                           rope_deltas=job.name, input_tokens=5,
                           peak_cache_bytes=20)
        def advance(self, state):
            assert state.rope_deltas == state.job.name
            state.cache[0].keys.nbytes += 2
            state.peak_cache_bytes = cache_size(state.cache)
            return 99 if state.pending == 11 else 11

    jobs = [Job(n, Path(n), n, "") for n in ("A", "B", "C")]
    reserves = {n: 25 for n in ("A", "B", "C")}
    r = FakeRunner()
    wide = schedule(jobs, reserves, 75, 4, r, verbose=False)
    tight = schedule(jobs, reserves, 50, 4, r, verbose=False)
    assert wide["peak_live_requests"] == 3
    assert tight["peak_live_requests"] == 2
    assert tight["deferred_count"] == 1
    assert tight["peak_reserved_bytes"] == 50
    assert tight["peak_resident_kv_bytes"] <= 50
    assert [e["request"] for e in tight["events"] if e["event"] == "admit"] == ["A", "B", "C"]
    for job in jobs:
        assert wide["records"][job.name]["token_ids"] == tight["records"][job.name]["token_ids"] == [10, 11]
    try:
        schedule(jobs, reserves, 10, 4, r, verbose=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Oversized job not rejected")

    # Verify that underestimated cache growth triggers the failure path.
    try:
        schedule(jobs, {n: 21 for n in reserves}, 100, 4, r, verbose=False)
    except RuntimeError as e:
        assert "exceeded its calibrated reservation" in str(e)
    else:
        raise AssertionError("Reservation overrun not detected")
    print("PASS: FIFO, admission, deferral, release, token parity, impossible job and overrun tests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--budget-mib", type=int, default=220)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--headroom-mib", type=int, default=4)
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.image.is_file():
        parser.error("Put the existing receipt.png in the project folder")
    if args.budget_mib <= 0 or args.max_tokens <= 0 or args.headroom_mib < 0:
        parser.error("Use positive budget and token cap, and nonnegative headroom")

    from PIL import Image
    from bench import trim
    with TemporaryDirectory() as tmp:
        cropped = Path(tmp) / "small_fixture.png"
        with Image.open(args.image) as image:
            trim(image.convert("RGB")).save(cropped)
        jobs = [
            Job("A", args.image, QUESTION, "135.60"),
            Job("B", cropped, "What is the price of the tripod? Return only the number with two decimal places.", "48.00"),
            Job("C", cropped, "What is the price of the lens? Return only the number with two decimal places.", "72.00"),
        ]
        runner = Runner()
        reservations = calibrate(runner, jobs, args.max_tokens, args.headroom_mib)
        roomy = sum(reservations.values())
        tight = args.budget_mib * MIB
        if tight < max(reservations.values()):
            parser.error("A single request exceeds the measured budget. "
                         f"Use at least {mib(max(reservations.values()))}.")
        if tight >= roomy:
            print("Both budgets can fit all requests; lower --budget-mib to observe deferral.")

        baseline = run_budget(runner, jobs, reservations, roomy, args.max_tokens, "roomy")
        limited = run_budget(runner, jobs, reservations, tight, args.max_tokens, "tight")
        parity = all(
            baseline["records"][j.name]["token_ids"] == limited["records"][j.name]["token_ids"]
            and baseline["records"][j.name]["finish"] == limited["records"][j.name]["finish"]
            for j in jobs
        )
        correct = all(
            result["records"][j.name]["answer"] == j.expected
            for result in (baseline, limited) for j in jobs
        )
        print("\nToken parity between budgets:", parity)
        print("Known answers correct:", correct)
        print("Tight budget respected at operation boundaries:",
              limited["peak_resident_kv_bytes"] <= tight and limited["peak_reserved_bytes"] <= tight)
        out = Path("results")
        out.mkdir(exist_ok=True)
        path = out / f"budget-{time_ns()}.json"
        path.write_text(json.dumps(
            dict(reservations=reservations, max_tokens=args.max_tokens,
                 headroom_mib=args.headroom_mib, baseline=baseline,
                 limited=limited, token_parity=parity, known_answers_correct=correct),
            indent=2,
        ))
        print("Results:", path)
        return 0 if parity and correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
