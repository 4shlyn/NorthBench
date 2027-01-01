"""NorthBench 08: model-aware KV reservation from cache shapes.

Place next to the previous NorthBench scripts. A small one-time model probe
learns per-layer KV geometry. The planner then exercises the installed MLX
cache classes with miniature tensors (one head, one channel) and scales their
storage extents to the real model dimensions. It does not run vision encoding,
attention, or language-model generation for every requested shape.

The estimate is validated against actual cache extents at runtime by the
existing admission scheduler. It bounds neither temporary GPU allocations nor
total system memory. Unknown cache types and probe mismatches fail closed.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, asdict
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

from northbench_decode import MODEL
from northbench_requests import Job, Request, Runner, MIB, mib
from northbench_batch import evaluate_cache, merge_caches
from northbench_adaptive import plan_groups
from northbench_scheduler import Profile, Spec, run_benchmark


@dataclass(frozen=True)
class Layout:
    cls: str
    key_heads: int
    key_dim: int
    value_heads: int
    value_dim: int
    key_dtype: object
    value_dtype: object

    @property
    def key_scale(self):
        return self.key_heads * self.key_dim

    @property
    def value_scale(self):
        return self.value_heads * self.value_dim


def learn_layout(layers):
    result = []
    for layer in layers:
        name = type(layer).__name__
        if name not in {"KVCache", "RotatingKVCache"}:
            raise RuntimeError(f"Unsupported cache geometry: {name}")
        k, v = layer.keys, layer.values
        if k is None or v is None or k.ndim != 4 or v.ndim != 4:
            raise RuntimeError("Expected dense [batch, heads, sequence, channels] KV")
        if k.shape[0] != 1 or v.shape[0] != 1:
            raise RuntimeError("Layout probe needs one independent request")
        if any(x <= 0 for x in (k.shape[1], k.shape[3], v.shape[1], v.shape[3])):
            raise RuntimeError("Invalid KV head dimensions")
        result.append(Layout(name, k.shape[1], k.shape[3], v.shape[1], v.shape[3],
                             k.dtype, v.dtype))
    if not result:
        raise RuntimeError("No KV layers")
    return tuple(result)


def actual_extents(layers):
    return [(int(c.keys.nbytes), int(c.values.nbytes)) for c in layers]


def scaled_extents(layers, layouts):
    if len(layers) != len(layouts):
        raise RuntimeError("Cache layer count changed")
    values = []
    for layer, layout in zip(layers, layouts):
        k, v = layer.keys, layer.values
        if k is None or v is None or k.ndim != 4 or v.ndim != 4:
            raise RuntimeError("Unexpected miniature cache tensors")
        if k.shape[1] != 1 or k.shape[3] != 1 or v.shape[1] != 1 or v.shape[3] != 1:
            raise RuntimeError("Miniature cache is not one head / channel")
        if k.dtype != layout.key_dtype or v.dtype != layout.value_dtype:
            raise RuntimeError("KV dtype changed")
        values.append((int(k.nbytes) * layout.key_scale,
                       int(v.nbytes) * layout.value_scale))
    return values


def total(extents):
    return sum(k + v for k, v in extents)


def input_length(runner, job):
    """Prepare multimodal tokens, but do not invoke either neural network."""
    prompt = runner.apply_chat_template(runner.processor, runner.config, job.prompt, num_images=1)
    inputs = runner.prepare_inputs(
        runner.processor, images=[str(job.image)], audio=None, prompts=prompt,
        image_token_index=runner.model.config.image_token_id,
    )
    ids = inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[-1] < 1:
        raise RuntimeError("Expected a single nonempty multimodal input")
    length = int(ids.shape[-1])
    # Prepared pixels are deliberately not retained or reused as model state.
    del inputs, ids
    runner.mx.synchronize()
    return length


class Planner:
    def __init__(self, runner, layouts, headroom_mib):
        self.runner = runner
        self.mx = runner.mx
        self.layouts = layouts
        self.headroom = headroom_mib
        self.memo = {}
        self.misses = 0
        self.hits = 0
        self.plan_ms = 0.0

    def append(self, layers, width, count):
        """Run only the cache update methods; no attention or model forward."""
        for layer, layout in zip(layers, self.layouts):
            update = getattr(layer, "update_and_fetch", None)
            if not callable(update):
                raise RuntimeError(f"Cache class {type(layer).__name__} has no update_and_fetch")
            shape = (width, 1, count, 1)
            k = self.mx.zeros(shape, dtype=layout.key_dtype)
            v = self.mx.zeros(shape, dtype=layout.value_dtype)
            update(k, v)
        evaluate_cache(self.mx, layers)

    def fresh(self, length):
        layers = self.runner.make_prompt_cache(self.runner.lm)
        if [type(c).__name__ for c in layers] != [x.cls for x in self.layouts]:
            raise RuntimeError("Fresh cache classes differ from probe")
        self.append(layers, 1, length)
        if any(int(c.offset) != length for c in layers):
            raise RuntimeError("Unexpected miniature prefill offsets")
        return layers

    def size(self, layers):
        return total(scaled_extents(layers, self.layouts))

    def reserve(self, n):
        return (ceil(n / MIB) + self.headroom) * MIB

    def estimate(self, lengths, caps):
        """Conservative envelope: retain every row through longest token cap.

        Actual EOS compaction can change allocation behavior; reserve headroom
        and verify actual storage at each scheduler operation boundary.
        """
        lengths, caps = tuple(lengths), tuple(caps)
        if not lengths or len(lengths) != len(caps) or min(lengths + caps) < 1:
            raise ValueError("Expected positive prompt lengths and output caps")
        key = lengths, caps
        if key in self.memo:
            self.hits += 1
            return self.memo[key]
        self.misses += 1
        start = perf_counter()
        states = []
        merged = None
        try:
            for i, (length, cap) in enumerate(zip(lengths, caps)):
                # No model state or image is accessed during a dry run.
                job = Job(str(i), Path("miniature"), "", "")
                states.append(Request(job, 0, cap, cache=self.fresh(length), input_tokens=length))
            independent = sum(self.size(s.cache) for s in states)
            if len(states) == 1:
                layers = states[0].cache
                prep_peak = independent
            else:
                merged = merge_caches(self.runner, states)
                layers = merged
                prep_peak = independent + self.size(layers)
                for state in states:
                    state.cache = None
            decode_peak = self.size(layers)
            # Include one extra update beyond the actual maximum-cap decode
            # loop. This is conservative at allocation-block boundaries.
            for _ in range(max(caps)):
                self.append(layers, len(lengths), 1)
                decode_peak = max(decode_peak, self.size(layers))
            p = Profile(self.reserve(max(prep_peak, decode_peak)),
                        self.reserve(decode_peak), prep_peak, decode_peak, lengths)
            self.memo[key] = p
            print(f"  Estimate inputs {lengths}, caps {caps}: "
                  f"startup {mib(p.startup_bytes)}, running {mib(p.running_bytes)}")
            return p
        finally:
            for state in states:
                if state.cache is not None:
                    state.cache.clear()
                    state.cache = None
            if merged is not None:
                merged.clear()
            self.mx.synchronize()
            self.plan_ms += (perf_counter() - start) * 1000


def verify_probe(runner, job, headroom):
    """One tiny real prefill + three real decode steps verify the dry model."""
    start = perf_counter()
    state = runner.prefill(job, 4)
    mini = []
    try:
        layouts = learn_layout(state.cache)
        planner = Planner(runner, layouts, headroom)
        mini = planner.fresh(state.input_tokens)
        checks = []
        for tick in range(4):
            a = actual_extents(state.cache)
            b = scaled_extents(mini, layouts)
            checks.append(dict(tick=tick, measured_bytes=total(a), estimated_bytes=total(b),
                               per_layer_equal=a == b))
            print(f"  Probe tick {tick}: real {mib(total(a))} | miniature estimate {mib(total(b))} "
                  f"| layer parity {a == b}")
            if a != b:
                for i, (real, predicted) in enumerate(zip(a, b)):
                    if real != predicted:
                        print(f"    layer {i} {layouts[i].cls}: real {real}, predicted {predicted}")
                raise RuntimeError("Cache-only planner did not reproduce the real model's allocation")
            if tick < 3:
                state.pending = runner.advance(state)
                planner.append(mini, 1, 1)
        print("  Validated per-layer KV geometry:", dict(Counter(x.cls for x in layouts)))
        return planner, checks, (perf_counter() - start) * 1000
    finally:
        state.cache = None
        state.rope_deltas = None
        mini.clear()
        runner.mx.synchronize()
        runner.mx.clear_cache()


def build_specs(jobs, caps, lengths, planner, capacity, window):
    """Shape-aware planning for arbitrary requests in bounded FIFO windows."""
    rows = [Request(job, 0, cap, input_tokens=length)
            for job, cap, length in zip(jobs, caps, lengths)]
    solo = []
    by_name = {}
    for row in rows:
        p = planner.estimate([row.input_tokens], [row.limit])
        spec = Spec([row.job], [row.limit], p)
        if p.startup_bytes > capacity:
            raise ValueError(f"{row.job.name} requires at least {mib(p.startup_bytes)}; "
                             f"budget is {mib(capacity)}")
        solo.append(spec)
        by_name[row.job.name] = spec
    groups = []
    for i in range(0, len(rows), window):
        for group in plan_groups(rows[i:i+window]):
            if len(group.rows) == 1:
                groups.append(by_name[group.rows[0].job.name])
                continue
            p = planner.estimate([r.input_tokens for r in group.rows],
                                 [r.limit for r in group.rows])
            if p.startup_bytes > capacity:
                print("  Split oversized group:", [r.job.name for r in group.rows])
                groups.extend(by_name[r.job.name] for r in group.rows)
            else:
                groups.append(Spec([r.job for r in group.rows], [r.limit for r in group.rows], p))
    if sorted(j.name for s in groups for j in s.jobs) != sorted(j.name for j in jobs):
        raise RuntimeError("Grouping lost or duplicated jobs")
    return solo, groups


def load_manifest(path, default_cap):
    data = json.loads(path.read_text())
    if not isinstance(data, list) or not data:
        raise ValueError("Manifest must be a nonempty JSON array")
    jobs, caps = [], []
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError("Each request must be an object")
        name = row.get("name", f"request-{i+1}")
        prompt = row.get("prompt")
        image_name = row.get("image")
        cap = row.get("max_tokens", default_cap)
        expected = row.get("expected", "")
        if not isinstance(name, str) or not name.strip() or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Request needs valid name and nonempty prompt")
        if not isinstance(image_name, str) or not image_name:
            raise ValueError("Request needs an image path")
        if type(cap) is not int or cap < 1 or not isinstance(expected, str):
            raise ValueError("Request needs a positive integer max_tokens and optional string expected")
        image = (path.parent / image_name).resolve()
        if not image.is_file():
            raise ValueError(f"Missing image: {image}")
        jobs.append(Job(name, image, prompt, expected))
        caps.append(cap)
    if len({job.name for job in jobs}) != len(jobs):
        raise ValueError("Request names must be unique")
    return jobs, caps


def demo_jobs(image, temporary, copies, cap):
    from PIL import Image
    from bench import trim
    cropped = temporary / "small_fixture.png"
    with Image.open(image) as raw:
        trim(raw.convert("RGB")).save(cropped)
    templates = [
        ("A", image, "Transcribe all visible text on the receipt, line by line."),
        ("B", cropped, "List the items, their individual prices, and the final total in JSON."),
        ("C", cropped, "Describe the receipt and explain how the total is calculated."),
    ]
    jobs = [Job(f"{name}{i}", path, prompt, "")
            for i in range(1, copies+1) for name, path, prompt in templates]
    return jobs, [cap] * len(jobs)


def self_test():
    # Model-free tests for scaling tensor extents and budgeted group decisions.
    class Tensor:
        def __init__(self, shape, dtype="fp16"):
            self.shape = tuple(shape)
            self.ndim = len(shape)
            self.dtype = dtype
            from math import prod
            self.nbytes = prod(shape) * 2
    KVCache = type("KVCache", (), {})
    RotatingKVCache = type("RotatingKVCache", (), {})
    real = KVCache()
    real.keys, real.values = Tensor([1, 8, 20, 64]), Tensor([1, 4, 20, 32])
    other = RotatingKVCache()
    other.keys, other.values = Tensor([1, 4, 10, 32]), Tensor([1, 4, 10, 32])
    layout = learn_layout([real, other])
    mini = KVCache()
    mini.keys, mini.values = Tensor([1, 1, 20, 1]), Tensor([1, 1, 20, 1])
    mini2 = RotatingKVCache()
    mini2.keys, mini2.values = Tensor([1, 1, 10, 1]), Tensor([1, 1, 10, 1])
    assert scaled_extents([mini, mini2], layout) == actual_extents([real, other])
    mini.keys = Tensor([3, 1, 20, 1])
    mini.values = Tensor([3, 1, 20, 1])
    a = scaled_extents([mini], layout[:1])
    assert a == [(real.keys.nbytes*3, real.values.nbytes*3)]

    class FakePlanner:
        def estimate(self, lengths, caps):
            n = sum(lengths) + (len(lengths)-1)*5
            return Profile(n, n, n, n, tuple(lengths))
    jobs = [Job(n, Path("fake"), "", "") for n in "ABC"]
    solo, groups = build_specs(jobs, [64]*3, [60, 10, 10], FakePlanner(), 65, 3)
    assert [s.names for s in groups] == [["A"], ["B", "C"]]
    _, groups = build_specs(jobs[1:], [64]*2, [10, 10], FakePlanner(), 20, 3)
    assert [s.names for s in groups] == [["B"], ["C"]]
    try:
        build_specs(jobs, [64]*3, [60, 10, 10], FakePlanner(), 50, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("Oversized singleton accepted")
    # Exercise the real Planner's dry-run loop and memo with a tiny cache
    # implementation whose allocation-block behavior is deterministic.
    class FakeMX:
        array = Tensor
        zeros = staticmethod(lambda shape, dtype: Tensor(shape, dtype))
        eval = staticmethod(lambda *arrays: None)
        synchronize = staticmethod(lambda: None)

    class Vector:
        def __init__(self, values):
            self.values = values
        def tolist(self):
            return self.values

    class Batch:
        def __init__(self, singles):
            self.offset = Vector([c.offset for c in singles])
            self.keys = Tensor((len(singles), 1, max(self.offset.values), 1))
            self.values = Tensor(self.keys.shape)
        def update_and_fetch(self, k, v):
            self.offset = Vector([n+k.shape[2] for n in self.offset.values])
            extent = ceil(max(self.offset.values)/4)*4
            self.keys = Tensor((k.shape[0], 1, extent, 1))
            self.values = Tensor(self.keys.shape)
        def filter(self, keep):
            raise AssertionError("Dry planner keeps all rows")

    # Use a cache named identically to the probed class.
    class KVCache:
        def __init__(self):
            self.offset = 0
            self.keys = self.values = None
        def update_and_fetch(self, k, v):
            self.offset += k.shape[2]
            extent = ceil(self.offset/4)*4
            self.keys = Tensor((1, 1, extent, 1))
            self.values = Tensor(self.keys.shape)
        @classmethod
        def merge(cls, singles):
            return Batch(singles)

    class FakeRunner:
        mx = FakeMX()
        lm = None
        def make_prompt_cache(self, lm):
            return [KVCache()]

    actual_planner = Planner(FakeRunner(), layout[:1], 0)
    reservation = actual_planner.estimate([5, 3], [3, 2])
    assert reservation.measured_prep_peak == 22*1280
    assert reservation.measured_decode_peak == 16*1280
    assert reservation.startup_bytes >= reservation.running_bytes
    assert actual_planner.estimate([5, 3], [3, 2]) is reservation
    assert actual_planner.hits == 1 and actual_planner.misses == 1
    print("PASS: per-layer KV geometry scaling, batched scaling, shape grouping, "
          "oversized-batch fallback, oversized-request rejection, dry-run overlap and memo reuse")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--manifest", type=Path, help="JSON array of requests: name, image, prompt, max_tokens")
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    parser.add_argument("--budget-mib", type=int, default=220)
    parser.add_argument("--headroom-mib", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--adaptive-only", action="store_true", help="Skip the solo parity benchmark")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if min(args.budget_mib, args.max_tokens, args.copies, args.window) < 1 or args.headroom_mib < 0:
        parser.error("Positive budget, caps, copies, window, and nonnegative headroom required")
    if args.manifest is None and not args.image.is_file():
        parser.error("Provide receipt.png or a manifest")
    from PIL import Image, ImageDraw
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if args.manifest:
            jobs, caps = load_manifest(args.manifest, args.max_tokens)
        else:
            jobs, caps = demo_jobs(args.image.resolve(), tmp, args.copies, args.max_tokens)

        runner = Runner()
        begin = perf_counter()
        print("\n--- ONE-TIME LAYOUT PROBE ---")
        # Fixed, small synthetic image. The probe is not a workload request.
        probe_path = tmp / "layout_probe.png"
        probe = Image.new("RGB", (256, 256), "white")
        ImageDraw.Draw(probe).text((30, 100), "LAYOUT PROBE", fill="black")
        probe.save(probe_path)
        planner, checks, probe_ms = verify_probe(
            runner, Job("layout-probe", probe_path, "Describe this image briefly.", ""), args.headroom_mib)
        print(f"  Probe time: {probe_ms:.1f} ms")

        print("\n--- TOKEN SHAPES (NO MODEL FORWARD) ---")
        t = perf_counter()
        seen = {}
        lengths = []
        for job in jobs:
            cache_key = str(job.image.resolve()), job.prompt
            if cache_key not in seen:
                seen[cache_key] = input_length(runner, job)
            lengths.append(seen[cache_key])
            print(f"  {job.name}: {lengths[-1]} prompt tokens")
        shape_ms = (perf_counter() - t) * 1000
        print("\n--- CACHE-ONLY RESERVATION PLANNING ---")
        cap = args.budget_mib * MIB
        solo, grouped = build_specs(jobs, caps, lengths, planner, cap, args.window)
        planning_ms = (perf_counter() - begin) * 1000
        print("Groups:", [s.names for s in grouped])
        print(f"  Profile memo: {planner.misses} unique shapes, {planner.hits} reused")
        print(f"  Token preparation {shape_ms:.1f} ms | mini-cache estimation {planner.plan_ms:.1f} ms")
        print(f"  Total preparation incl. single probe: {planning_ms:.1f} ms")
        print("  No full-cap model forward pass was used for any workload reservation.")

        results = {}
        if not args.adaptive_only:
            results["solo"] = run_benchmark(runner, "planned_solo", solo, cap)
        results["adaptive"] = run_benchmark(runner, "planned_adaptive", grouped, cap)
        parity = None
        if "solo" in results:
            a, b = results["solo"]["records"], results["adaptive"]["records"]
            parity = a.keys() == b.keys() and all(
                (a[n]["token_ids"], a[n]["finish"]) == (b[n]["token_ids"], b[n]["finish"]) for n in a)
        known = [j for j in jobs if j.expected]
        correct = None if not known else all(
            j.expected == result["records"][j.name]["answer"]
            for result in results.values() for j in known)
        passed = (parity is not False and correct is not False
                  and all(r["budget_respected"] for r in results.values()))
        print("\n--- PLANNER SUMMARY ---")
        print(f"Preparation time: {planning_ms:.1f} ms | probe only: {probe_ms:.1f} ms")
        print(f"Profile reuse: {planner.hits} hits / {planner.misses} misses")
        print("Exact token/finish parity:", parity if parity is not None else "not tested")
        print("Known answers correct:", correct if correct is not None else "not evaluated")
        print("All checks passed:", passed)
        for key, result in results.items():
            print(f"  {key}: elapsed {result['elapsed_ms']:.1f} ms | "
                  f"planning + inference {planning_ms+result['elapsed_ms']:.1f} ms | "
                  f"KV {mib(result['peak_kv_with_overlap_bytes'])} | forwards {result['forward_calls']}")
        print("Single comparative trial: timing is preliminary.")
        path = Path("results") / f"planner-{time_ns()}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(model=MODEL, mlx=version("mlx"), mlx_vlm=version("mlx-vlm"),
            layout=[dict(cls=x.cls, key_heads=x.key_heads, key_dim=x.key_dim,
                         value_heads=x.value_heads, value_dim=x.value_dim,
                         key_dtype=str(x.key_dtype), value_dtype=str(x.value_dtype)) for x in planner.layouts],
            probe_checks=checks, probe_ms=probe_ms, shape_ms=shape_ms,
            cache_only_ms=planner.plan_ms, planning_ms=planning_ms, profile_hits=planner.hits,
            profile_misses=planner.misses, profiles=[
                dict(lengths=list(k[0]), caps=list(k[1]), **asdict(v)) for k,v in planner.memo.items()],
            groups=[s.names for s in grouped], input_tokens=lengths, capped_tokens=caps,
            budget_mib=args.budget_mib, results=results, parity=parity,
            known_answers_correct=correct, all_checks_pass=passed), indent=2))
        print("Results:", path)
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
