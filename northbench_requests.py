"""NorthBench milestone 03: isolated request state and KV cache lifecycle.

Copy next to northbench_decode.py, bench.py and receipt.png. The real
model run compares serial vs token-interleaved execution, with two
different document inputs and prompts. No true GPU batching yet.
"""
import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from northbench_decode import MODEL, QUESTION, eos_ids

MIB = 1024 ** 2


@dataclass
class Job:
    name: str
    image: Path
    prompt: str
    expected: str


@dataclass
class Request:
    job: Job
    pending: int
    limit: int
    cache: Any = None
    rope_deltas: Any = None
    input_tokens: int = 0
    produced: list[int] = field(default_factory=list)
    finish: str | None = None
    peak_cache_bytes: int | None = None

    def step(self, advance, stop_ids):
        """Commit one predicted token, then optionally predict the next."""
        if self.finish is not None:
            raise ValueError("Cannot step a finished request")
        if self.pending in stop_ids:
            self.finish = "eos"
            return
        self.produced.append(self.pending)
        if len(self.produced) >= self.limit:
            self.finish = "max_tokens"
            return
        self.pending = advance(self)

    def release(self):
        if self.finish is None:
            raise ValueError("Cannot release an unfinished request")
        self.cache = None
        self.rope_deltas = None


def round_robin(states, advance, stop_ids, on_step, on_finish):
    """Run one decode step per runnable request before rotating."""
    ready = deque(states)
    while ready:
        state = ready.popleft()
        state.step(advance, stop_ids)
        on_step(state)
        if state.finish is None:
            ready.append(state)
        else:
            on_finish(state)


def self_test():
    job_a = Job("A", Path("a"), "a", "")
    job_b = Job("B", Path("b"), "b", "")
    a = Request(job_a, 10, 10, cache=object(), rope_deltas="A")
    b = Request(job_b, 20, 2, cache=object(), rope_deltas="B")
    trace = []
    def advance(s):
        assert s.rope_deltas == s.job.name
        assert s.cache is not None
        trace.append(s.job.name)
        return s.pending + 1
    round_robin([a, b], advance, {12}, lambda s: None, lambda s: s.release())
    assert trace == ["A", "B", "A"], trace
    assert a.produced == [10, 11] and a.finish == "eos"
    assert b.produced == [20, 21] and b.finish == "max_tokens"
    assert a.cache is None and b.cache is None
    try:
        a.step(advance, {12})
    except ValueError:
        pass
    else:
        raise AssertionError("Finished request stepped again")
    from types import SimpleNamespace
    tensor = SimpleNamespace(nbytes=1024)
    layer = SimpleNamespace(keys=tensor, values=tensor)
    assert cache_size([layer]) == 2048
    assert cache_size([SimpleNamespace(keys=None, values=None)]) == 0
    assert cache_size([object()]) is None
    print("Round-robin, EOS, token cap, isolation, release and cache byte-accounting checks passed.")


def cache_size(cache):
    """Total exposed key/value array sizes; may include spare capacity.

    This measures tensor extents, not OS memory or unique physical allocations.
    None means at least one cache representation is unrecognized.
    """
    total = 0
    for layer in cache:
        if not hasattr(layer, "keys") or not hasattr(layer, "values"):
            return None
        for tensor in (layer.keys, layer.values):
            if tensor is None:
                continue
            if not hasattr(tensor, "nbytes"):
                return None
            total += int(tensor.nbytes)
    return total


def mib(n):
    return "unknown" if n is None else f"{n / MIB:.2f} MiB"


class Runner:
    def __init__(self):
        import mlx.core as mx
        from mlx_vlm import load
        from mlx_vlm.models.cache import make_prompt_cache
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config, prepare_inputs
        self.mx = mx
        self.make_prompt_cache = make_prompt_cache
        self.apply_chat_template = apply_chat_template
        self.prepare_inputs = prepare_inputs
        print("Loading one shared model", flush=True)
        self.model, self.processor = load(MODEL)
        self.lm = self.model.language_model
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.config = load_config(MODEL)
        self.stop_ids = eos_ids(self.tokenizer, self.model.config,
                                getattr(self.model.config, "text_config", None),
                                self.lm.config, self.config)
        if not self.stop_ids:
            raise RuntimeError("Missing EOS IDs")
        self.mx.synchronize()

    def report_memory(self, label):
        self.mx.synchronize()
        print(f"  {label}: MLX active {mib(self.mx.get_active_memory())}, "
              f"allocator cache {mib(self.mx.get_cache_memory())}")

    def predict(self, output):
        return int(self.mx.argmax(output.logits[0, -1, :]).item())

    def prefill(self, job, limit):
        mx = self.mx
        start = perf_counter()
        prompt = self.apply_chat_template(self.processor, self.config, job.prompt, num_images=1)
        inputs = self.prepare_inputs(
            self.processor, images=[str(job.image)], audio=None,
            prompts=prompt, image_token_index=self.model.config.image_token_id,
        )
        ids = inputs["input_ids"]
        mask = inputs.get("attention_mask")
        if mask is None:
            mask = inputs.get("mask")
        if ids.shape[0] != 1 or (mask is not None and not bool(mx.all(mask == 1).item())):
            raise ValueError("Expected one unpadded request")

        features = self.model.get_input_embeddings(
            input_ids=ids, pixel_values=inputs["pixel_values"], mask=mask,
            image_grid_thw=inputs["image_grid_thw"],
        )
        cache = self.make_prompt_cache(self.lm)
        result = self.lm(
            ids, inputs_embeds=features.inputs_embeds, cache=cache,
            position_ids=features.position_ids, rope_deltas=features.rope_deltas,
            visual_pos_masks=features.visual_pos_masks,
            deepstack_visual_embeds=features.deepstack_visual_embeds,
            logits_to_keep=1,
        )
        pending = self.predict(result)
        mx.synchronize()
        state = Request(
            job=job, pending=pending, limit=limit, cache=cache,
            rope_deltas=features.rope_deltas, input_tokens=int(ids.shape[-1]),
            peak_cache_bytes=cache_size(cache),
        )
        # Drop prefill-only arrays before measuring retained request state.
        del inputs, ids, mask, features, result
        mx.synchronize()
        if state.rope_deltas is None:
            raise RuntimeError("Expected request-specific RoPE deltas for multimodal inference")
        print(f"Prefill {job.name}: {state.input_tokens} tokens, "
              f"cached arrays {mib(state.peak_cache_bytes)}, "
              f"{(perf_counter()-start)*1000:.1f} ms")
        print("  cache types:", dict(Counter(type(c).__name__ for c in cache)),
              "RoPE deltas:", state.rope_deltas.tolist(),
              "first cache offset:", cache[0].offset)
        self.report_memory("prefill complete")
        return state

    def advance(self, state):
        # Explicitly supply the current request's positional state because
        # the shared language model retains mutable RoPE metadata internally.
        output = self.lm(
            self.mx.array([[state.pending]], dtype=self.mx.int32),
            cache=state.cache,
            rope_deltas=state.rope_deltas,
            logits_to_keep=1,
        )
        token = self.predict(output)
        self.mx.synchronize()
        size = cache_size(state.cache)
        if size is not None:
            state.peak_cache_bytes = max(state.peak_cache_bytes or 0, size)
        return token

    def trace(self, state):
        print(f"  step {state.job.name} | emitted {len(state.produced)} | "
              f"offset {state.cache[0].offset} | "
              f"KV arrays {mib(cache_size(state.cache))} | "
              f"{state.finish or 'runnable'}")

    def finish(self, state):
        print(f"Finished {state.job.name}: "
              f"{self.tokenizer.decode(state.produced, skip_special_tokens=True)!r}")
        self.report_memory("before release")
        state.release()
        self.report_memory("after release")

    def run_serial(self, jobs, limit):
        print("\n--- SERIAL ---")
        results = {}
        for job in jobs:
            s = self.prefill(job, limit)
            round_robin([s], self.advance, self.stop_ids, self.trace, self.finish)
            results[job.name] = (list(s.produced), s.finish)
        self.mx.clear_cache()
        self.report_memory("serial done (allocator cache cleared)")
        return results

    def run_interleaved(self, jobs, limit):
        print("\n--- INTERLEAVED ---")
        states = [self.prefill(job, limit) for job in jobs]
        cache_ids = [id(c) for s in states for c in s.cache]
        assert len(set(cache_ids)) == len(cache_ids), "Aliased cache objects"
        round_robin(states, self.advance, self.stop_ids, self.trace, self.finish)
        results = {s.job.name: (list(s.produced), s.finish) for s in states}
        self.mx.clear_cache()
        self.report_memory("all requests finished (allocator cache cleared)")
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.image.is_file() or args.max_tokens < 1:
        parser.error("Provide a valid receipt image and positive token limit.")

    # A second input grid is useful for testing context isolation. Keep the
    # earlier receipt crop only as a test fixture, not as a runtime optimization.
    from PIL import Image
    from bench import trim
    with TemporaryDirectory() as tmp:
        second = Path(tmp) / "fixture_b.png"
        with Image.open(args.image) as raw:
            trim(raw.convert("RGB")).save(second)
        jobs = [
            Job("A", args.image, QUESTION, "135.60"),
            Job("B", second,
                "What is the price of the tripod? Return only the number with two decimal places.",
                "48.00"),
        ]
        runner = Runner()
        runner.report_memory("model only")
        serial = runner.run_serial(jobs, args.max_tokens)
        interleaved = runner.run_interleaved(jobs, args.max_tokens)
        same_all = True
        correct_all = True
        print("\n--- ISOLATION CHECK ---")
        for job in jobs:
            same = serial[job.name] == interleaved[job.name]
            answer = runner.tokenizer.decode(interleaved[job.name][0], skip_special_tokens=True).strip()
            print(job.name, "serial == interleaved token IDs and finish reason:", same,
                  "answer:", repr(answer), "known answer match:", answer == job.expected)
            same_all = same_all and same
            correct_all = correct_all and answer == job.expected
        print("Isolation test passed:", same_all)
        print("Known answers both correct:", correct_all)
        return 0 if same_all and correct_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
