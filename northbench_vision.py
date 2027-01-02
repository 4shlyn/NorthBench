"""NorthBench: resumable vision-transformer prefill.

Requires northbench_prefill.py and the existing NorthBench dependencies.
Single-image Cohere Compass only. Native patch, position, transformer-block,
DeepStack, and projection modules are reused without modifying weights.
One scheduling turn executes a bounded number of whole vision blocks.

Compare a native blocking vision stage + chunked language prefill against
a resumable vision stage + the same chunked language prefill. One streaming
request A is already running when image request B arrives. All inputs and
generation rules stay identical. No interruption inside a GPU kernel.
"""
import argparse
import importlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter, time_ns
from tempfile import TemporaryDirectory

from northbench_requests import Job, Runner, MIB, cache_size
from northbench_decode import MODEL, QUESTION
from northbench_prefill import PreparedPrefill, Stream, spans, gap_metrics, visual_prefix


def array_bytes(arrays):
    """Exposed retained tensor extents, not unique physical allocations."""
    seen = set()
    total = 0
    for a in arrays:
        if a is not None and id(a) not in seen:
            seen.add(id(a))
            total += int(a.nbytes)
    return total


def feature_arrays(f):
    if f is None:
        return []
    d = f.deepstack_visual_embeds
    return [f.inputs_embeds, f.position_ids, f.rope_deltas, f.visual_pos_masks,
            d.position_mask, *d.embeddings]


def block_group(tower, hidden, cu, rope, start, end, captured):
    """Execute native blocks in order with their original DeepStack taps."""
    if not 0 <= start < end <= len(tower.blocks):
        raise ValueError("Invalid vision block interval")
    taps = tower.deepstack_visual_indexes
    for i in range(start,end):
        hidden = tower.blocks[i](hidden,cu,rope)
        if i in taps:
            captured.append(tower.deepstack_merger_list[taps.index(i)](hidden))
    return hidden


class VisionWork:
    """Explicit continuation state; no monkey patch or recomputation."""
    def __init__(self, runner, job, width):
        self.r = runner
        self.job = job
        self.width = width
        self.tower = runner.model.vision_tower
        self.stage = "input"
        self.index = 0
        self.ids = self.pixels = self.grid = self.mask = None
        self.hidden = self.cu = self.rope = self.projected = None
        self.captured = []
        self.features = None
        self.module = importlib.import_module(type(runner.model).__module__)
        for attr in ("patch_embed","fast_pos_embed_interpolate","rot_pos_emb",
                     "use_rope","blocks","deepstack_visual_indexes",
                     "deepstack_merger_list","merger"):
            if not hasattr(self.tower,attr):
                raise RuntimeError(f"Unsupported installed vision tower: missing {attr}")
        for attr in ("masked_scatter","DeepstackVisualFeatures","InputEmbeddingsFeatures"):
            if not hasattr(self.module,attr):
                raise RuntimeError(f"Unsupported installed feature wrapper: missing {attr}")
        taps = list(self.tower.deepstack_visual_indexes)
        if (not taps or len(set(taps)) != len(taps) or
            any(i < 0 or i >= len(self.tower.blocks) for i in taps) or
            len(taps) != len(self.tower.deepstack_merger_list)):
            raise RuntimeError("Unexpected DeepStack tap configuration")
        if width < 1:
            raise ValueError("Positive block group required")

    @property
    def alive(self):
        return self.stage != "ready"

    def retained(self):
        return array_bytes([self.ids,self.pixels,self.grid,self.mask,self.hidden,
                            self.cu,self.rope,self.projected,*self.captured,
                            *feature_arrays(self.features)])

    def materialize(self,*arrays):
        mx = self.r.mx
        present = [a for a in arrays if a is not None]
        if present:
            mx.eval(*present)
        mx.synchronize()

    def next_label(self):
        if self.stage == "blocks":
            end = min(self.index+self.width,len(self.tower.blocks))
            return f"vision_blocks_{self.index}:{end}"
        return f"vision_{self.stage}"

    def step(self):
        r = self.r
        mx = r.mx
        tower = self.tower
        if self.stage == "input":
            prompt = r.apply_chat_template(r.processor,r.config,self.job.prompt,num_images=1)
            inputs = r.prepare_inputs(
                r.processor, images=[str(self.job.image)], audio=None, prompts=prompt,
                image_token_index=r.model.config.image_token_id)
            self.ids = inputs["input_ids"]
            self.pixels = inputs["pixel_values"]
            self.grid = inputs["image_grid_thw"]
            self.mask = inputs.get("attention_mask")
            if self.mask is None:
                self.mask = inputs.get("mask")
            if self.ids.ndim != 2 or self.ids.shape[0] != 1:
                raise RuntimeError("Expected a single unpadded request")
            if self.mask is not None and not bool(mx.all(self.mask == 1).item()):
                raise RuntimeError("Padding is unsupported")
            if tuple(self.grid.shape) != (1,3):
                raise RuntimeError("Only one image is supported")
            t,h,w = (int(v) for v in self.grid.tolist()[0])
            if t != 1 or min(h,w) < 1:
                raise RuntimeError("Expected one single-frame image")
            self.materialize(self.ids,self.pixels,self.grid,self.mask)
            self.stage = "stem"

        elif self.stage == "stem":
            # Same trained patch and learned position modules as native.
            dtype = tower.patch_embed.proj.weight.dtype
            self.hidden = tower.patch_embed(self.pixels.astype(dtype))
            self.hidden = self.hidden + tower.fast_pos_embed_interpolate(self.grid).astype(self.hidden.dtype)
            self.rope = tower.rot_pos_emb(self.grid) if tower.use_rope else None
            _,h,w = (int(v) for v in self.grid.tolist()[0])
            # A single-frame image has one attention sequence.
            self.cu = mx.array([0,h*w],dtype=mx.int32)
            if self.hidden.shape[0] != h*w:
                raise RuntimeError("Unexpected vision patch length")
            self.materialize(self.hidden,self.rope,self.cu)
            self.pixels = None
            self.stage = "blocks"

        elif self.stage == "blocks":
            end = min(self.index+self.width,len(tower.blocks))
            old_count = len(self.captured)
            self.hidden = block_group(tower,self.hidden,self.cu,self.rope,
                                      self.index,end,self.captured)
            # All new taps must materialize too, not just the last hidden
            # state. Otherwise lazy evaluation leaks work into later turns.
            self.materialize(self.hidden,*self.captured[old_count:])
            self.index = end
            if self.index == len(tower.blocks):
                self.stage = "project"

        elif self.stage == "project":
            if len(self.captured) != len(tower.deepstack_visual_indexes):
                raise RuntimeError("Missing intermediate visual features")
            self.projected = tower.merger(self.hidden)
            self.materialize(self.projected)
            self.hidden = self.rope = self.cu = None
            self.stage = "assemble"

        elif self.stage == "assemble":
            # Use the installed model's own scatter and positional routines.
            # Preserve all DeepStack rows and native-resolution image tokens.
            text = r.lm.model.embed_tokens(self.ids)
            visual_mask = self.ids == r.model.config.image_token_id
            expanded = mx.broadcast_to(visual_mask[...,None],text.shape)
            if int(expanded.sum().item()) != self.projected.size:
                raise RuntimeError("Visual projection and token count do not match")
            combined = self.module.masked_scatter(text,expanded,self.projected)
            position,delta = r.lm.get_rope_index(
                self.ids,image_grid_thw=self.grid,attention_mask=self.mask)
            deepstack = self.module.DeepstackVisualFeatures(
                embeddings=list(self.captured),position_mask=visual_mask)
            self.features = self.module.InputEmbeddingsFeatures(
                inputs_embeds=combined,visual_pos_masks=visual_mask,
                deepstack_visual_embeds=deepstack,position_ids=position,
                rope_deltas=delta,attention_mask=self.mask)
            self.materialize(self.ids,*feature_arrays(self.features))
            self.projected = self.grid = self.mask = None
            self.captured.clear()
            self.stage = "ready"
        else:
            raise RuntimeError("Cannot step completed vision work")

    def transfer(self, prepared):
        if self.alive or self.features is None or prepared.features is not None:
            raise RuntimeError("Invalid transfer to language prefill")
        f = self.features
        prepared.ids = self.ids
        prepared.n = int(self.ids.shape[-1])
        prepared.features = f
        if (tuple(f.inputs_embeds.shape[:2]) != (1,prepared.n) or
            f.position_ids.shape[-1] != prepared.n or f.rope_deltas is None):
            raise RuntimeError("Misaligned language-model input features")
        mask = f.deepstack_visual_embeds.position_mask
        if tuple(mask.shape) != (1,prepared.n):
            raise RuntimeError("Misaligned visual mask")
        prepared.prefix = visual_prefix(mask.tolist()[0])
        if any(x.ndim != 2 or x.shape[0] != prepared.prefix[-1]
               for x in f.deepstack_visual_embeds.embeddings):
            raise RuntimeError("DeepStack rows are not aligned")
        prepared.cache = self.r.make_prompt_cache(self.r.lm)
        self.features = self.ids = None

    def close(self):
        self.ids = self.pixels = self.grid = self.mask = None
        self.hidden = self.cu = self.rope = self.projected = self.features = None
        self.captured.clear()
        self.r.mx.synchronize()


def verify_features(runner, job, width):
    """Run native and resumed paths separately; compare actual arrays."""
    print("\n=== VISION FEATURE PARITY (outside timing) ===",flush=True)
    native = PreparedPrefill(runner,job,16)
    resumed = PreparedPrefill(runner,job,16)
    vision = VisionWork(runner,job,width)
    mx = runner.mx
    results = {}
    try:
        native.prepare()
        while vision.alive:
            vision.step()
        vision.transfer(resumed)
        def compare(name,a,b):
            if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
                raise RuntimeError(f"{name}: feature shape/dtype mismatch")
            exact = bool(mx.all(a==b).item())
            maxdiff = float(mx.max(mx.abs(a.astype(mx.float32)-b.astype(mx.float32))).item())
            results[name] = dict(exact=exact,max_abs_diff=maxdiff,shape=list(a.shape))
            print(f"  {name}: exact {exact} | max abs diff {maxdiff:.6g}")
        compare("input_ids",native.ids,resumed.ids)
        for key in ("inputs_embeds","position_ids","rope_deltas","visual_pos_masks"):
            compare(key,getattr(native.features,key),getattr(resumed.features,key))
        va,vb = (x.features.deepstack_visual_embeds for x in (native,resumed))
        compare("deepstack_mask",va.position_mask,vb.position_mask)
        if len(va.embeddings) != len(vb.embeddings):
            raise RuntimeError("DeepStack layer count mismatch")
        for i,(a,b) in enumerate(zip(va.embeddings,vb.embeddings)):
            compare(f"deepstack_{i}",a,b)
        return results
    finally:
        native.close()
        resumed.close()
        vision.close()
        mx.clear_cache()


def cooperative_steps(stepper, operation, yield_decode):
    while stepper.alive:
        operation(stepper.next_label(),stepper.step)
        # Yield at every synchronized stage boundary, even after assembly.
        yield_decode()


def run_trial(runner,jobs,mode,width,chunk,kv_budget,activation_budget,a_cap):
    mx = runner.mx
    mx.clear_cache()
    mx.reset_peak_memory()
    start = perf_counter()
    def now():
        return (perf_counter()-start)*1000
    a = b = vision = None
    prep = PreparedPrefill(runner,jobs[1],16)
    events = []
    peak_kv = peak_activation = 0
    def check():
        nonlocal peak_kv,peak_activation
        caches = [prep.cache]+[s.state.cache for s in (a,b) if s is not None]
        sizes = [cache_size(c) for c in caches if c is not None]
        if any(s is None for s in sizes):
            raise RuntimeError("Unknown KV representation")
        kv = sum(sizes)
        activation = (vision.retained() if vision is not None else 0) + array_bytes(
            [prep.ids,*feature_arrays(prep.features)])
        peak_kv = max(peak_kv,kv)
        peak_activation = max(peak_activation,activation)
        if kv > kv_budget or activation > activation_budget:
            raise RuntimeError("Observed retained-tensor budget exceeded at operation boundary")
    def operation(label,fn):
        begin = now()
        fn()
        mx.synchronize()
        end = now()
        check()
        events.append(dict(op=label,start_ms=begin,end_ms=end,ms=end-begin))
        if label.startswith(("vision_","lm_")):
            print(f"    {label:25} {end-begin:7.1f} ms",flush=True)
    def yield_a():
        if a.alive:
            operation("A_decode",a.tick)
    try:
        a = Stream(runner,runner.prefill(jobs[0],a_cap),now)
        check()
        for _ in range(3):
            yield_a()
        if not a.alive:
            raise RuntimeError("A completed before B arrived")
        arrival = now()
        if mode == "native":
            operation("vision_native",prep.prepare)
            yield_a()
        elif mode == "resumable":
            vision = VisionWork(runner,jobs[1],width)
            cooperative_steps(vision,operation,yield_a)
            vision.transfer(prep)
            check()
        else:
            raise ValueError("Unknown policy")
        vision_end = max(e["end_ms"] for e in events if e["op"].startswith("vision_"))
        plan = spans(prep.n,chunk)
        for i,(s,t) in enumerate(plan):
            operation(f"lm_{s}:{t}",lambda:prep.run_chunk(s,t))
            if i+1 < len(plan):
                yield_a()
        b = Stream(runner,prep.finish(),now)
        check()
        operation("B_decode",b.tick)
        while a.alive or b.alive:
            yield_a()
            if b.alive:
                operation("B_decode",b.tick)
        elapsed = now()
        ar,br = a.record(),b.record()
        ve = [e for e in events if e["op"].startswith("vision_")]
        le = [e for e in events if e["op"].startswith("lm_")]
        vg = gap_metrics(a.times,arrival,vision_end)
        lg = gap_metrics(a.times,le[0]["start_ms"],le[-1]["end_ms"])
        r = dict(mode=mode,a_max_token_gap_ms=vg["max_token_gap_ms"],
          max_no_token_during_vision_ms=vg["max_no_token_inside_lm_prefill_ms"],
          a_tokens_during_vision=vg["tokens_during_lm_prefill"],
          max_no_token_during_lm_ms=lg["max_no_token_inside_lm_prefill_ms"],
          a_tokens_during_lm=lg["tokens_during_lm_prefill"],
          max_vision_turn_ms=max(e["ms"] for e in ve),
          vision_compute_ms=sum(e["ms"] for e in ve),
          lm_compute_ms=sum(e["ms"] for e in le),
          b_ttft_ms=None if br["first_ms"] is None else br["first_ms"]-arrival,
          a_latency_ms=ar["completion_ms"],b_latency_ms=br["completion_ms"]-arrival,
          elapsed_ms=elapsed,peak_kv_bytes=peak_kv,peak_exposed_activation_bytes=peak_activation,
          peak_mlx_active_bytes=mx.get_peak_memory(),
          a_active_through_prefill=any(t>=le[-1]["end_ms"] for t in a.times),
          events=events,records={"A":ar,"B":br})
        print(f"    A max gap {r['a_max_token_gap_ms']:.1f} ms | vision gap "
              f"{r['max_no_token_during_vision_ms']:.1f} ms | "
              f"A tokens during vision {r['a_tokens_during_vision']}")
        print(f"    B TTFT {r['b_ttft_ms']} ms | elapsed {elapsed:.1f} ms | "
              f"KV {peak_kv/MIB:.2f} MiB",flush=True)
        return r
    finally:
        if vision is not None:
            vision.close()
        prep.close()
        for stream in (a,b):
            if stream is not None:
                stream.state.cache = stream.state.rope_deltas = None
        mx.synchronize()
        mx.clear_cache()


def self_test():
    from types import SimpleNamespace
    from northbench_prefill import self_test as prefill_test
    prefill_test()
    trace = []
    def block(i):
        def f(h,cu,rope):
            trace.append(i)
            return h+i+1
        return f
    tower = SimpleNamespace(blocks=[block(i) for i in range(5)],
        deepstack_visual_indexes=[1,4],deepstack_merger_list=[lambda h:h*10,lambda h:h*100])
    cap = []
    h = block_group(tower,0,None,None,0,2,cap)
    assert h == 3 and cap == [30]
    h = block_group(tower,h,None,None,2,4,cap)
    h = block_group(tower,h,None,None,4,5,cap)
    assert h == 15 and cap == [30,1500] and trace == list(range(5))
    class Fake:
        n = 0
        @property
        def alive(self): return self.n < 3
        def next_label(self): return str(self.n)
        def step(self): self.n += 1
    order = []
    def op(label,f):
        order.append(label); f()
    cooperative_steps(Fake(),op,lambda:order.append("A"))
    assert order == ["0","A","1","A","2","A"]
    arr = SimpleNamespace(nbytes=128)
    assert array_bytes([arr,None,arr,SimpleNamespace(nbytes=64)]) == 192
    print("PASS: vision block order, DeepStack taps, continuation yields and retained-byte accounting")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--image",type=Path,default=Path(__file__).with_name("receipt.png"))
    p.add_argument("--layers-per-turn",type=int,default=2)
    p.add_argument("--chunk-size",type=int,default=256)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--kv-budget-mib",type=int,default=512)
    p.add_argument("--activation-budget-mib",type=int,default=256)
    p.add_argument("--a-cap",type=int,default=96)
    a = p.parse_args()
    if a.self_test:
        self_test()
        return 0
    if (not a.image.is_file() or min(a.layers_per_turn,a.chunk_size,a.repeats,
                                    a.kv_budget_mib,a.activation_budget_mib)<1
            or not 4<=a.a_cap<=256):
        p.error("Invalid image, widths, repeats, budgets or token cap")
    from PIL import Image
    from bench import trim
    from importlib.metadata import version
    trials = []
    passed = True
    with TemporaryDirectory(prefix="northbench-vision-") as tmp:
        short = Path(tmp)/"small.png"
        with Image.open(a.image) as img:
            trim(img.convert("RGB")).save(short)
        jobs = [Job("A",short,"List the receipt items, prices, subtotal, tax and total in JSON.",""),
                Job("B",a.image,QUESTION,"135.60")]
        runner = Runner()
        print("Versions:",version("mlx"),version("mlx-vlm"))
        if "cohere_compass" not in type(runner.lm).__module__:
            raise RuntimeError("This adapter targets Cohere Compass only")
        print("Vision blocks:",len(runner.model.vision_tower.blocks))
        print("\n=== WARMUP ===")
        warm=runner.prefill(jobs[0],4)
        for _ in range(3):
            warm.pending=runner.advance(warm)
        warm.cache=warm.rope_deltas=None
        runner.mx.synchronize()
        runner.mx.clear_cache()
        features=verify_features(runner,jobs[1],a.layers_per_turn)
        features_exact=all(x["exact"] for x in features.values())
        print("Feature equality gate:",features_exact)
        for k in range(a.repeats):
            order=["native","resumable"] if k%2==0 else ["resumable","native"]
            print(f"\n=== TRIAL {k+1}/{a.repeats}: {' -> '.join(order)} ===")
            runs={}
            for mode in order:
                print(f"\n  {mode.upper()}",flush=True)
                runs[mode]=run_trial(runner,jobs,mode,a.layers_per_turn,a.chunk_size,
                    a.kv_budget_mib*MIB,a.activation_budget_mib*MIB,a.a_cap)
            ref=runs["native"]["records"]
            parity=all((ref[j]["tokens"],ref[j]["finish"]) ==
                (runs["resumable"]["records"][j]["tokens"],runs["resumable"]["records"][j]["finish"])
                for j in ("A","B"))
            known=all(r["records"]["B"]["answer"]=="135.60" for r in runs.values())
            coverage=all(r["a_active_through_prefill"] for r in runs.values())
            passed=passed and parity and known and coverage
            trials.append(dict(order=order,token_parity=parity,known_answer=known,
                               sufficient_overlap=coverage,runs=runs))
            print("  Token/finish parity:",parity,"| B known answer:",known,
                  "| A active throughout:",coverage)
    keys=("a_max_token_gap_ms","max_no_token_during_vision_ms","a_tokens_during_vision",
          "max_no_token_during_lm_ms","a_tokens_during_lm","max_vision_turn_ms",
          "vision_compute_ms","lm_compute_ms","b_ttft_ms","elapsed_ms",
          "a_latency_ms","b_latency_ms","peak_kv_bytes","peak_exposed_activation_bytes",
          "peak_mlx_active_bytes")
    summary={}
    print("\n=== MEDIAN SUMMARY ===")
    for mode in ("native","resumable"):
        summary[mode]={key: median(t["runs"][mode][key] for t in trials
            if t["runs"][mode][key] is not None)
            if any(t["runs"][mode][key] is not None for t in trials) else None for key in keys}
        print(mode.upper())
        for key,val in summary[mode].items():
            if val is None: print(f"  {key}: unavailable")
            elif key.endswith("_bytes"): print(f"  {key}: {val/MIB:.2f} MiB")
            else: print(f"  {key}: {val:.2f}")
    print("Feature equality gate:",features_exact)
    print("Token correctness and overlap gate:",passed)
    print("Combined adoption gate:",features_exact and passed)
    print("Note: native intermediate activations are not exposed; retained activation peaks are")
    print("not directly comparable. MLX peak active memory includes both paths' temporary arrays.")
    if a.repeats<2:
        print("PRELIMINARY: repeat with --repeats 4 to balance policy order.")
    path=Path("results")/f"vision-{time_ns()}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(model=MODEL,mlx=version("mlx"),mlx_vlm=version("mlx-vlm"),
         layers_per_turn=a.layers_per_turn,chunk_size=a.chunk_size,a_cap=a.a_cap,
         kv_budget_mib=a.kv_budget_mib,activation_budget_mib=a.activation_budget_mib,
         feature_parity=features,feature_equality_gate=features_exact,token_gate=passed,
         adoption_gate=features_exact and passed,trials=trials,summary=summary),indent=2,allow_nan=False))
    print("Results:",path)
    return 0 if features_exact and passed else 1


if __name__=="__main__":
    raise SystemExit(main())
