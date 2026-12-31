"""NorthBench 05: actual GPU-batched decoding against round-robin decoding.

Place beside northbench_requests.py, northbench_decode.py, bench.py, receipt.png.
The two modes use the same independent vision/prompt prefills, greedy token
selection and per-request stopping rules. Only the decode execution changes.
This experiment does not enforce the previous milestone's KV budget.
"""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

from northbench_decode import MODEL, QUESTION
from northbench_requests import Job, Request, Runner, cache_size, mib


def decode_loop(states, stop_ids, forward, compact):
    """Each tick commits predictions, removes finished rows, predicts survivors.

    `compact(old_rows, survivor_indices)` must preserve the given row order.
    `forward(rows)` returns one next-token ID for each surviving row.
    """
    live = list(states)
    while live:
        keep = []
        for i, state in enumerate(live):
            if state.finish is not None or state.limit < 1:
                raise ValueError("Invalid live request")
            if state.pending in stop_ids:
                state.finish = "eos"
            else:
                state.produced.append(state.pending)
                if len(state.produced) >= state.limit:
                    state.finish = "max_tokens"
            if state.finish is None:
                keep.append(i)
        if len(keep) != len(live):
            compact(live, keep)
            live = [live[i] for i in keep]
        if not live:
            break
        predictions = forward(live)
        if len(predictions) != len(live):
            raise RuntimeError("Model returned incorrect number of batch rows")
        for state, token in zip(live, predictions):
            state.pending = int(token)


def state_size(states):
    total = 0
    for state in states:
        if state.cache is not None:
            size = cache_size(state.cache)
            if size is None:
                return None
            total += size
    return total


def evaluate_cache(mx, layers):
    """Synchronize materialized cache tensors and available row metadata."""
    arrays = []
    for layer in layers:
        for attr in ("keys", "values", "offset", "left_padding"):
            value = getattr(layer, attr, None)
            if isinstance(value, mx.array):
                arrays.append(value)
    if arrays:
        mx.eval(*arrays)
    mx.synchronize()


def merge_caches(runner, states):
    count = len(states)
    if not count:
        raise ValueError("Empty initial batch")
    widths = {len(state.cache) for state in states}
    if len(widths) != 1:
        raise RuntimeError("Mismatched layer count")
    layers = []
    for i in range(len(states[0].cache)):
        singles = [s.cache[i] for s in states]
        cls = type(singles[0])
        if any(type(c) is not cls for c in singles):
            raise RuntimeError(f"Cache type mismatch at layer {i}")
        merge = getattr(cls, "merge", None)
        if not callable(merge):
            raise RuntimeError(f"Installed {cls.__module__}.{cls.__name__} has no merge()")
        try:
            layer = merge(singles)
        except Exception as exc:
            raise RuntimeError(f"Cannot merge layer {i} ({cls.__name__}): {exc}") from exc
        if not callable(getattr(layer, "filter", None)):
            raise RuntimeError(f"{type(layer).__name__} has no filter()")
        if layer.keys is None or int(layer.keys.shape[0]) != count:
            raise RuntimeError(f"Unexpected batch cache shape at layer {i}")
        # Individual prompt lengths must survive in the per-row offset vector.
        offset = getattr(layer, "offset", None)
        expected = [int(c.offset) for c in singles]
        if hasattr(offset, "tolist"):
            actual = offset.tolist()
        else:
            actual = offset
        if actual != expected:
            raise RuntimeError(f"Layer {i} offsets: expected {expected}, got {actual}")
        layers.append(layer)
    evaluate_cache(runner.mx, layers)
    return layers


def run_mode(runner, jobs, caps, mode):
    mx = runner.mx
    mx.clear_cache()
    mx.synchronize()
    mx.reset_peak_memory()
    print(f"\n--- {mode.upper()} ---", flush=True)
    begin = perf_counter()
    states = []
    layers = []
    step_times = []
    steps = []
    rows_trace = []
    forward_calls = 0
    row_predictions = 0
    peak_kv = 0
    merge_ms = 0.0
    compact_ms = 0.0
    completion = {}

    def measure(size):
        nonlocal peak_kv
        if size is None:
            raise RuntimeError("Unknown cache storage; cannot measure KV bytes")
        peak_kv = max(peak_kv, size)

    try:
        for job, cap in zip(jobs, caps):
            states.append(runner.prefill(job, cap))
            measure(state_size(states))
        mx.synchronize()
        prefill_ms = (perf_counter() - begin) * 1000
        prefill_peak_active = mx.get_peak_memory()
        mx.reset_peak_memory()
        decode_start = perf_counter()
        if mode == "batched":
            t = perf_counter()
            layers = merge_caches(runner, states)
            initial_bytes = state_size(states)
            merged_bytes = cache_size(layers)
            if initial_bytes is None or merged_bytes is None:
                raise RuntimeError("Cannot measure merged cache")
            print("  merged cache types:", dict(Counter(type(c).__name__ for c in layers)))
            print("  first cache offsets:", layers[0].offset.tolist())
            print(f"  independent KV: {mib(initial_bytes)} -> merged KV: {mib(merged_bytes)}")
            measure(merged_bytes)
            # The batch now owns the cache; drop all independent-cache references.
            for state in states:
                state.cache = None
            mx.synchronize()
            merge_ms = (perf_counter() - t) * 1000

        def compact(old_rows, keep):
            nonlocal compact_ms
            t = perf_counter()
            keep_set = set(keep)
            for i, state in enumerate(old_rows):
                if i not in keep_set:
                    completion[state.job.name] = (perf_counter() - begin) * 1000
                    state.release()
            if mode == "batched":
                if keep:
                    indices = mx.array(keep, dtype=mx.int32)
                    for layer in layers:
                        layer.filter(indices)
                        if int(layer.keys.shape[0]) != len(keep):
                            raise RuntimeError("Filter failed to compact batch rows")
                    evaluate_cache(mx, layers)
                    measure(cache_size(layers))
                    print("  compacted batch:", [old_rows[i].job.name for i in keep])
                else:
                    layers.clear()
            mx.synchronize()
            compact_ms += (perf_counter() - t) * 1000

        def forward(live):
            nonlocal forward_calls, row_predictions
            t = perf_counter()
            if mode == "round_robin":
                ids = []
                for state in live:
                    ids.append(runner.advance(state))
                    forward_calls += 1
                    measure(state_size(states))
            else:
                tokens = mx.array([[s.pending] for s in live], dtype=mx.int32)
                deltas = mx.concatenate([s.rope_deltas.reshape(1, 1) for s in live], axis=0)
                output = runner.lm(tokens, cache=layers, rope_deltas=deltas, logits_to_keep=1)
                if tuple(output.logits.shape[:2]) != (len(live), 1):
                    raise RuntimeError(f"Unexpected logits shape {output.logits.shape}")
                ids = mx.argmax(output.logits[:, -1, :], axis=-1).tolist()
                del output
                mx.synchronize()
                forward_calls += 1
                measure(cache_size(layers))
            mx.synchronize()
            duration = (perf_counter() - t) * 1000
            step_times.append(duration)
            rows_trace.append(len(live))
            row_predictions += len(live)
            steps.append({"rows": [s.job.name for s in live], "ms": duration})
            return ids

        decode_loop(states, runner.stop_ids, forward, compact)
        mx.synchronize()
        decode_ms = (perf_counter() - decode_start) * 1000
        peak_decode_active = mx.get_peak_memory()
        records = {
            s.job.name: {
                "input_tokens": s.input_tokens,
                "token_ids": s.produced,
                "finish": s.finish,
                "answer": runner.tokenizer.decode(s.produced, skip_special_tokens=True).strip(),
                "completed_ms": completion[s.job.name],
            }
            for s in states
        }
        result = dict(
            mode=mode, prefill_ms=prefill_ms, decode_ms=decode_ms,
            end_to_end_ms=prefill_ms + decode_ms, merge_ms=merge_ms,
            compact_ms=compact_ms, forward_calls=forward_calls,
            row_predictions=row_predictions, decode_ticks=len(step_times),
            max_forward_batch=max(rows_trace, default=0) if mode == "batched" else int(forward_calls > 0),
            median_tick_ms=median(step_times) if step_times else None,
            predictions_per_s=row_predictions / (decode_ms / 1000) if decode_ms > 0 else None,
            peak_retained_kv_bytes=peak_kv,
            peak_prefill_active_bytes=prefill_peak_active,
            peak_decode_active_bytes=peak_decode_active,
            steps=steps, records=records,
        )
        for name, record in records.items():
            print(f"  {name}: {record['answer']!r}, {record['finish']}, {len(record['token_ids'])} tokens")
        print(f"  prefill {prefill_ms:.1f} ms | decode {decode_ms:.1f} ms (incl. merge/filter)")
        print(f"  decode forwards: {forward_calls} | predicted rows: {row_predictions} "
              f"| max forward batch: {result['max_forward_batch']}")
        print(f"  merge: {merge_ms:.1f} ms | compaction/release: {compact_ms:.1f} ms")
        print(f"  peak retained KV at boundaries: {mib(peak_kv)}")
        print(f"  peak MLX active: prefill {mib(prefill_peak_active)}, decode {mib(peak_decode_active)}")
        return result
    finally:
        # Avoid keeping the model's transient allocator buffers between modes.
        layers.clear()
        for state in states:
            state.cache = None
            state.rope_deltas = None
        mx.synchronize()
        mx.clear_cache()


def self_test():
    # A EOS on second tick; B reaches cap on third; C keeps decoding.
    jobs = [Job(n, Path("fake"), "", "") for n in "ABC"]
    caps = [8, 3, 8]
    initial = [10, 20, 30]
    table = {10: 99, 20: 21, 21: 22, 30: 31, 31: 32, 32: 99}
    expected = [([10], "eos"), ([20, 21, 22], "max_tokens"), ([30, 31, 32], "eos")]
    for batched in (False, True):
        states = [Request(j, token, cap) for j, token, cap in zip(jobs, initial, caps)]
        trace = []
        row_ids = list("ABC")

        def compact(old, keep):
            assert row_ids == [s.job.name for s in old]
            row_ids[:] = [row_ids[i] for i in keep]

        def forward(rows):
            assert row_ids == [s.job.name for s in rows]
            if batched:
                trace.append("".join(row_ids))
            else:
                trace.extend(row_ids)
            return [table[s.pending] for s in rows]

        decode_loop(states, {99}, forward, compact)
        assert [(s.produced, s.finish) for s in states] == expected
        assert row_ids == []
        assert trace == (["ABC", "BC", "C"] if batched else list("ABCBCC")), trace
    s = Request(jobs[0], 99, 1)
    decode_loop([s], {99}, lambda _: (_ for _ in ()).throw(AssertionError("Unexpected forward")),
                lambda rows, keep: None)
    assert s.finish == "eos" and not s.produced
    s = Request(jobs[0], 10, 2)
    try:
        decode_loop([s], {99}, lambda _: [], lambda rows, keep: None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Wrong row count was accepted")
    print("PASS: batching row order, EOS, unequal limits, survivor compaction, and invalid row counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--workload", choices=["short", "long"], default="short")
    parser.add_argument("--exercise-filter", action="store_true",
                        help="Cap B at one token to force it to exit before the other rows.")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    limit = args.max_tokens if args.max_tokens is not None else (16 if args.workload == "short" else 96)
    if limit < 1 or args.runs < 1 or not args.image.is_file():
        parser.error("Use a valid receipt image, positive token cap and positive run count.")

    from PIL import Image
    from bench import trim
    with TemporaryDirectory() as tmp:
        cropped = Path(tmp) / "small_fixture.png"
        with Image.open(args.image) as image:
            trim(image.convert("RGB")).save(cropped)
        if args.workload == "short":
            jobs = [
                Job("A", args.image, QUESTION, "135.60"),
                Job("B", cropped, "What is the price of the tripod? Return only the number with two decimal places.", "48.00"),
                Job("C", cropped, "What is the price of the lens? Return only the number with two decimal places.", "72.00"),
            ]
        else:
            # Descriptive output gives the decode loop more work. No exact
            # ground truth is assumed for prose; compare generated token IDs.
            jobs = [
                Job("A", args.image, "Transcribe all visible text on the receipt, line by line.", ""),
                Job("B", cropped, "List the items, their individual prices, and the final total in JSON.", ""),
                Job("C", cropped, "Describe the receipt and explain how the total is calculated.", ""),
            ]
        caps = [limit, 1 if args.exercise_filter else limit, limit]
        runner = Runner()
        print("Versions:", "mlx", version("mlx"), "mlx-vlm", version("mlx-vlm"))
        pairs = []
        all_parity = True
        all_correct = True
        for attempt in range(args.runs):
            print(f"\n=== PAIR {attempt + 1}/{args.runs} ===")
            order = ("round_robin", "batched") if attempt % 2 == 0 else ("batched", "round_robin")
            results = {mode: run_mode(runner, jobs, caps, mode) for mode in order}
            single, batch = results["round_robin"], results["batched"]
            parity = all(
                (single["records"][j.name]["token_ids"], single["records"][j.name]["finish"])
                == (batch["records"][j.name]["token_ids"], batch["records"][j.name]["finish"])
                for j in jobs
            )
            correct = None if args.workload == "long" else all(
                r["records"][j.name]["answer"] == j.expected
                for r in (single, batch)
                for i, j in enumerate(jobs) if not (args.exercise_filter and i == 1)
            )
            all_parity = all_parity and parity
            all_correct = all_correct and correct is not False
            pairs.append(dict(order=order, token_parity=parity, known_answers_correct=correct, **results))
            print("\n--- COMPARISON ---")
            print("Token IDs and finish reasons identical:", parity)
            print("Known answers correct:", correct if correct is not None else "not evaluated (long-form)")
            if args.exercise_filter:
                print("B deliberately truncated; excluded from known-answer check.")
            if not parity:
                print("WARNING: output changed; inspect token IDs in results before interpreting speed.")
            print(f"Decode forward calls: {single['forward_calls']} -> {batch['forward_calls']}")
            print(f"Decode wall time: {single['decode_ms']:.1f} -> {batch['decode_ms']:.1f} ms")
            if batch["decode_ms"] > 0:
                print(f"Observed decode speed ratio: {single['decode_ms']/batch['decode_ms']:.2f}x")
        path = Path("results") / f"batch-{time_ns()}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(model=MODEL, workload=args.workload, caps=caps,
                                        exercise_filter=args.exercise_filter, pairs=pairs,
                                        token_parity=all_parity,
                                        known_answers_correct=all_correct if args.workload == "short" else None),
                                   indent=2))
        print("\nResults:", path)
        if args.runs == 1:
            print("Single paired trial: timing is preliminary, not a robust speedup estimate.")
        else:
            a = median(p["round_robin"]["decode_ms"] for p in pairs)
            b = median(p["batched"]["decode_ms"] for p in pairs)
            print(f"Median decode wall time across pairs: {a:.1f} -> {b:.1f} ms")
        return 0 if all_parity and all_correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
