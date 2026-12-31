"""NorthBench 06: shape-aware decode scheduling on one shared MLX model.

Put this file beside northbench_batch.py, northbench_requests.py,
northbench_decode.py, bench.py and receipt.png. No new dependencies.
All requests are prefilled independently; the policy partitions the ready
requests into stable decode groups. Finished rows are removed dynamically.
This is a static-cohort scheduler, not continuous admission or a hard
memory-budget guarantee. It does not change any model inputs or weights.
"""
import argparse
from dataclasses import dataclass, field
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

from northbench_decode import MODEL, QUESTION
from northbench_requests import Job, Request, Runner, cache_size, mib
from northbench_batch import decode_loop, evaluate_cache, merge_caches, run_mode, state_size


def fill_ratio(rows):
    """Useful prompt slots / slots after padding to longest input.

    A shape proxy for padding cost, not an exact KV-byte estimate: rotating
    caches and allocation blocks can make the actual storage different.
    """
    if not rows or any(r.input_tokens <= 0 for r in rows):
        raise ValueError("Expected positive input token counts")
    return sum(r.input_tokens for r in rows) / (len(rows) * max(r.input_tokens for r in rows))


@dataclass
class Group:
    rows: list[Request]
    cache: list | None = None
    # Per-call history lets us verify that a batch actually executes.
    calls: int = 0
    predicted_rows: int = 0


def plan_groups(states, min_fill=0.8, min_decode_cap=32, max_batch=4):
    """Group similar input lengths, prioritizing long permitted decodes.

    Generation caps are known at admission. Actual generated lengths are not;
    no oracle or calibration output is used to choose groups. A cap below
    min_decode_cap keeps a request independent. Sort compatible requests by
    input length, greedily fill groups, and restore deterministic arrival order.
    """
    if not (0 < min_fill <= 1 and min_decode_cap > 0 and max_batch >= 1):
        raise ValueError("Invalid grouping policy thresholds")
    if len({s.job.name for s in states}) != len(states):
        raise ValueError("Duplicate request names")
    for s in states:
        if s.input_tokens <= 0 or s.limit < 1 or s.finish is not None:
            raise ValueError("Invalid ready request")
    ordinal = {s.job.name: i for i, s in enumerate(states)}
    eligible = sorted(
        (s for s in states if s.limit >= min_decode_cap),
        key=lambda s: (s.input_tokens, ordinal[s.job.name]),
    )
    partitions = [[s] for s in states if s.limit < min_decode_cap]
    current = []
    for state in eligible:
        trial = current + [state]
        if current and (len(trial) > max_batch or fill_ratio(trial) < min_fill):
            partitions.append(current)
            current = []
        current.append(state)
    if current:
        partitions.append(current)

    # Match prefill arrival order within each group and between groups.
    # This also makes row mappings deterministic when prompt lengths tie.
    for group in partitions:
        group.sort(key=lambda s: ordinal[s.job.name])
    partitions.sort(key=lambda group: ordinal[group[0].job.name])
    assert sorted(s.job.name for rows in partitions for s in rows) == sorted(ordinal)
    return [Group(rows) for rows in partitions]


def grouped_decode(states, groups, stop_ids, run_group, shrink_group, on_finish):
    """Drive all groups one tick at a time using the existing greedy loop.

    run_group(group) predicts one token for each current row in group order.
    shrink_group(group, row_indices) removes finished cache rows in place.
    The global request order may differ from the sorted grouping order.
    """
    def compact(old_rows, keep):
        survivor_names = {old_rows[i].job.name for i in keep}
        for group in groups:
            indices = [i for i, s in enumerate(group.rows) if s.job.name in survivor_names]
            if len(indices) != len(group.rows):
                shrink_group(group, indices)
                group.rows = [group.rows[i] for i in indices]
        for state in old_rows:
            if state.job.name not in survivor_names:
                on_finish(state)

    def forward(live):
        pending = {}
        for group in groups:
            if not group.rows:
                continue
            tokens = run_group(group)
            if len(tokens) != len(group.rows):
                raise RuntimeError("Wrong number of predictions for group")
            group.calls += 1
            group.predicted_rows += len(group.rows)
            for state, token in zip(group.rows, tokens):
                if state.job.name in pending:
                    raise RuntimeError("Request appears in more than one group")
                pending[state.job.name] = int(token)
        if set(pending) != {s.job.name for s in live}:
            raise RuntimeError("Lost or duplicate request in group scheduler")
        return [pending[s.job.name] for s in live]

    decode_loop(states, stop_ids, forward, compact)


def run_adaptive(runner, jobs, caps, policy):
    mx = runner.mx
    mx.clear_cache()
    mx.synchronize()
    mx.reset_peak_memory()
    print("\n--- ADAPTIVE ---", flush=True)
    begin = perf_counter()
    states = []
    groups = []
    steps = []
    decisions = []
    completion = {}
    peak_kv = 0
    peak_merge_overlap = 0
    merge_ms = 0.0
    compact_ms = 0.0
    max_batch = 0

    def resident():
        total = state_size(states)
        if total is None:
            raise RuntimeError("Cannot account for independent KV tensors")
        for group in groups:
            if group.cache is not None:
                size = cache_size(group.cache)
                if size is None:
                    raise RuntimeError("Cannot account for batch KV tensors")
                total += size
        return total

    def measure():
        nonlocal peak_kv
        peak_kv = max(peak_kv, resident())

    try:
        for job, cap in zip(jobs, caps):
            states.append(runner.prefill(job, cap))
            measure()
        mx.synchronize()
        prefill_ms = (perf_counter() - begin) * 1000
        prefill_peak_active = mx.get_peak_memory()
        mx.reset_peak_memory()
        decode_start = perf_counter()

        groups = plan_groups(states, **policy)
        print("  Policy:", policy)
        for group in groups:
            names = [s.job.name for s in group.rows]
            ratio = fill_ratio(group.rows)
            individual = state_size(group.rows)
            if len(group.rows) == 1:
                print(f"  SOLO {names}: {group.rows[0].input_tokens} prompt tokens")
                decisions.append(dict(rows=names, mode="solo", prompt_fill=ratio,
                                      input_tokens=[s.input_tokens for s in group.rows],
                                      independent_kv_bytes=individual))
                continue

            t = perf_counter()
            group.cache = merge_caches(runner, group.rows)
            combined = cache_size(group.cache)
            # Both independent caches and merged caches coexist during merge.
            # Count this overlap separately from steady retained KV.
            peak_merge_overlap = max(peak_merge_overlap, resident())
            for state in group.rows:
                state.cache = None
            mx.synchronize()
            took = (perf_counter() - t) * 1000
            merge_ms += took
            measure()
            print(f"  BATCH {names}: prompt fill {ratio:.1%}, "
                  f"KV {mib(individual)} -> {mib(combined)}, merge {took:.1f} ms")
            decisions.append(dict(rows=names, mode="batch", prompt_fill=ratio,
                                  input_tokens=[s.input_tokens for s in group.rows],
                                  independent_kv_bytes=individual,
                                  merged_kv_bytes=combined, merge_ms=took))

        def shrink(group, keep):
            nonlocal compact_ms
            t = perf_counter()
            if group.cache is not None:
                if keep:
                    indices = mx.array(keep, dtype=mx.int32)
                    for layer in group.cache:
                        layer.filter(indices)
                        if int(layer.keys.shape[0]) != len(keep):
                            raise RuntimeError("Cache compaction failed")
                    evaluate_cache(mx, group.cache)
                    print("  compacted group:", [group.rows[i].job.name for i in keep])
                else:
                    group.cache.clear()
                    group.cache = None
            mx.synchronize()
            compact_ms += (perf_counter() - t) * 1000
            # Finished solo rows are released by on_finish below.

        def on_finish(state):
            completion[state.job.name] = (perf_counter() - begin) * 1000
            state.release()
            mx.synchronize()
            measure()

        def advance_group(group):
            nonlocal max_batch
            t = perf_counter()
            rows = group.rows
            width = len(rows)
            if group.cache is None:
                if width != 1:
                    raise RuntimeError("Independent group must have one row")
                ids = [runner.advance(rows[0])]
            else:
                tokens = mx.array([[s.pending] for s in rows], dtype=mx.int32)
                deltas = mx.concatenate([s.rope_deltas.reshape(1, 1) for s in rows], axis=0)
                output = runner.lm(tokens, cache=group.cache, rope_deltas=deltas, logits_to_keep=1)
                if tuple(output.logits.shape[:2]) != (width, 1):
                    raise RuntimeError(f"Unexpected logits shape {output.logits.shape}")
                ids = mx.argmax(output.logits[:, -1, :], axis=-1).tolist()
                del output
            mx.synchronize()
            measure()
            max_batch = max(max_batch, width)
            steps.append(dict(rows=[s.job.name for s in rows], ms=(perf_counter() - t) * 1000))
            return ids

        grouped_decode(states, groups, runner.stop_ids, advance_group, shrink, on_finish)
        mx.synchronize()
        decode_ms = (perf_counter() - decode_start) * 1000
        peak_decode_active = mx.get_peak_memory()
        records = {
            s.job.name: dict(input_tokens=s.input_tokens, token_ids=s.produced,
                             finish=s.finish, completed_ms=completion[s.job.name],
                             answer=runner.tokenizer.decode(s.produced, skip_special_tokens=True).strip())
            for s in states
        }
        calls = sum(g.calls for g in groups)
        rows = sum(g.predicted_rows for g in groups)
        result = dict(mode="adaptive", prefill_ms=prefill_ms, decode_ms=decode_ms,
                      end_to_end_ms=prefill_ms + decode_ms, merge_ms=merge_ms,
                      compact_ms=compact_ms, forward_calls=calls,
                      row_predictions=rows, max_forward_batch=max_batch,
                      predictions_per_s=rows / (decode_ms / 1000) if decode_ms > 0 else None,
                      peak_retained_kv_bytes=peak_kv,
                      peak_merge_overlap_kv_bytes=peak_merge_overlap,
                      peak_prefill_active_bytes=prefill_peak_active,
                      peak_decode_active_bytes=peak_decode_active,
                      groups=decisions, steps=steps, records=records)
        for name, record in records.items():
            print(f"  {name}: {record['answer']!r}, {record['finish']}, {len(record['token_ids'])} tokens")
        print(f"  prefill {prefill_ms:.1f} ms | decode {decode_ms:.1f} ms (incl. planning/merge/filter)")
        print(f"  decode forwards: {calls} | predicted rows: {rows} | max forward batch: {max_batch}")
        print(f"  merge: {merge_ms:.1f} ms | compaction: {compact_ms:.1f} ms")
        print(f"  peak retained KV at boundaries: {mib(peak_kv)}")
        print(f"  peak KV extents with merge overlap: {mib(peak_merge_overlap)}")
        print(f"  peak MLX active: prefill {mib(prefill_peak_active)}, decode {mib(peak_decode_active)}")
        return result
    finally:
        for group in groups:
            if group.cache is not None:
                group.cache.clear()
                group.cache = None
        for state in states:
            state.cache = None
            state.rope_deltas = None
        mx.synchronize()
        mx.clear_cache()


def self_test():
    jobs = [Job(n, Path("fake"), "", "") for n in "ABCDE"]

    def make(lengths, caps):
        return [Request(job, 10 * (i+1), cap, input_tokens=length)
                for i, (job, length, cap) in enumerate(zip(jobs, lengths, caps))]

    def names(groups):
        return ["".join(s.job.name for s in g.rows) for g in groups]

    states = make([1517, 327, 323], [96, 96, 96])
    assert names(plan_groups(states)) == ["A", "BC"]
    assert names(plan_groups(make([1520, 329, 329], [16, 16, 16]))) == ["A", "B", "C"]
    assert names(plan_groups(make([323, 1517, 327], [96, 96, 96]))) == ["AC", "B"]
    assert names(plan_groups(make([323, 325, 327], [96, 16, 96]))) == ["AC", "B"]
    assert names(plan_groups(make([323, 325, 327, 330, 332], [96]*5))) == ["ABCD", "E"]
    assert names(plan_groups(states, min_fill=0.4)) == ["ABC"]

    # Actual scheduler control flow with nonadjacent rows. A finishes on EOS,
    # B reaches its cap, C keeps decoding; preserve token mapping after shrink.
    states = make([323, 1517, 327], [96, 3, 96])
    maps = {10: 99, 20: 21, 21: 22, 30: 31, 31: 32, 32: 99}
    groups = plan_groups(states, min_decode_cap=1)
    calls = []
    shrinks = []
    releases = []

    def advance(group):
        calls.append("".join(s.job.name for s in group.rows))
        return [maps[s.pending] for s in group.rows]

    def shrink(group, keep):
        shrinks.append(("".join(s.job.name for s in group.rows), tuple(keep)))

    def finish(state):
        releases.append(state.job.name)
        state.release()

    grouped_decode(states, groups, {99}, advance, shrink, finish)
    assert calls == ["AC", "B", "C", "B", "C"], calls
    assert shrinks == [("AC", (1,)), ("B", ()), ("C", ())], shrinks
    assert releases == ["A", "B", "C"], releases
    assert [(s.produced, s.finish) for s in states] == [
        ([10], "eos"), ([20, 21, 22], "max_tokens"), ([30, 31, 32], "eos")
    ]
    assert sum(g.calls for g in groups) == 5
    assert sum(g.predicted_rows for g in groups) == 6
    assert all(not g.rows for g in groups)
    print("PASS: shape grouping, short-cap bypass, batch-width limit, policy threshold, "
          "nonadjacent row mapping, EOS, per-request caps, compaction and accounting")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    parser.add_argument("--workload", choices=["short", "long", "mixed"], default="long")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--min-fill", type=float, default=0.8)
    parser.add_argument("--min-decode-cap", type=int, default=32)
    parser.add_argument("--max-batch", type=int, default=4)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.image.is_file() or args.runs < 1 or (args.max_tokens is not None and args.max_tokens < 1):
        parser.error("Use a valid receipt.png, positive run count and positive token cap.")
    if not (0 < args.min_fill <= 1 and args.min_decode_cap > 0 and args.max_batch >= 1):
        parser.error("Invalid policy thresholds")
    policy = dict(min_fill=args.min_fill, min_decode_cap=args.min_decode_cap, max_batch=args.max_batch)

    from PIL import Image
    from bench import trim
    with TemporaryDirectory() as tmp:
        cropped = Path(tmp) / "small_fixture.png"
        with Image.open(args.image) as image:
            trim(image.convert("RGB")).save(cropped)
        short = [
            Job("A", args.image, QUESTION, "135.60"),
            Job("B", cropped, "What is the price of the tripod? Return only the number with two decimal places.", "48.00"),
            Job("C", cropped, "What is the price of the lens? Return only the number with two decimal places.", "72.00"),
        ]
        long = [
            Job("A", args.image, "Transcribe all visible text on the receipt, line by line.", ""),
            Job("B", cropped, "List the items, their individual prices, and the final total in JSON.", ""),
            Job("C", cropped, "Describe the receipt and explain how the total is calculated.", ""),
        ]
        if args.workload == "short":
            jobs, caps = short, [16]*3
        elif args.workload == "long":
            jobs, caps = long, [96]*3
        else:
            jobs, caps = [short[0], long[1], long[2]], [16, 96, 96]
        if args.max_tokens is not None:
            caps = [min(cap, args.max_tokens) for cap in caps]
        runner = Runner()
        print("Versions:", "mlx", version("mlx"), "mlx-vlm", version("mlx-vlm"))
        modes = ["round_robin", "batched", "adaptive"]
        trials = []
        all_pass = True
        for i in range(args.runs):
            rotation = i % len(modes)
            order = modes[rotation:] + modes[:rotation]
            print(f"\n=== TRIAL {i+1}/{args.runs} | {' -> '.join(order)} ===")
            results = {}
            for mode in order:
                results[mode] = (run_adaptive(runner, jobs, caps, policy)
                                 if mode == "adaptive" else run_mode(runner, jobs, caps, mode))

            def signature(mode, name):
                r = results[mode]["records"][name]
                return r["token_ids"], r["finish"]

            parity = {mode: all(signature(mode, j.name) == signature("round_robin", j.name)
                                for j in jobs) for mode in ("batched", "adaptive")}
            known = [j for j in jobs if j.expected]
            correct = None if not known else all(
                results[mode]["records"][j.name]["answer"] == j.expected
                for j in known for mode in modes
            )
            all_pass = all_pass and all(parity.values()) and correct is not False
            trials.append(dict(order=order, token_parity=parity, known_answers_correct=correct, modes=results))
            print("\n--- TRIAL COMPARISON ---")
            print("Token / finish parity vs round-robin:", parity)
            print("Known answers correct:", correct if correct is not None else "not evaluated (long-form)")
            for mode in modes:
                r = results[mode]
                print(f"  {mode:12} decode {r['decode_ms']:8.1f} ms | "
                      f"calls {r['forward_calls']:3} | KV {mib(r['peak_retained_kv_bytes'])}")

        print("\n--- MEDIAN RESULTS ---")
        summary = {}
        for mode in modes:
            runs = [t["modes"][mode] for t in trials]
            summary[mode] = {key: median(r[key] for r in runs) for key in
                             ("prefill_ms", "decode_ms", "end_to_end_ms", "forward_calls",
                              "peak_retained_kv_bytes", "peak_decode_active_bytes", "predictions_per_s")}
            r = summary[mode]
            print(f"  {mode:12} decode {r['decode_ms']:8.1f} ms | total {r['end_to_end_ms']:8.1f} ms | "
                  f"calls {r['forward_calls']:5.1f} | KV {mib(r['peak_retained_kv_bytes'])}")
        a = summary["adaptive"]
        for base in ("round_robin", "batched"):
            b = summary[base]
            if a["decode_ms"] > 0:
                print(f"  adaptive vs {base}: {b['decode_ms'] / a['decode_ms']:.2f}x decode speed ratio")
            print(f"  adaptive vs {base}: "
                  f"{100*(1-a['peak_retained_kv_bytes']/b['peak_retained_kv_bytes']):+.1f}% retained KV reduction")
        print("All token/finish and available known-answer checks passed:", all_pass)
        if args.runs < 3:
            print("Preliminary timing. Use --runs 3 for a balanced order comparison.")
        path = Path("results") / f"adaptive-{time_ns()}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(model=MODEL, workload=args.workload, caps=caps,
                                        policy=policy, trials=trials, summary=summary,
                                        all_checks_pass=all_pass), indent=2))
        print("Results:", path)
        return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
