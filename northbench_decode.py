"""NorthBench 02: a single-request multimodal greedy decoder.

Place this file beside bench.py and receipt.png. Run with NorthBench's
existing virtual environment. The only high-level generate() call is
the correctness reference, after the custom decoder has finished.
"""
import argparse
import statistics
from pathlib import Path
from time import perf_counter

MODEL = "mlx-community/North-Micro-Vision-Instruct-4bit"
QUESTION = "What is the total including tax? Return only the number with two decimal places."


def greedy_loop(first_token, advance, stop_ids, limit):
    """The loop owns the emitted tokens and the stopping decision."""
    emitted = []
    token = first_token
    while len(emitted) < limit:
        if token in stop_ids:
            return emitted, "eos"
        emitted.append(token)
        if len(emitted) == limit:
            break
        token = advance(token)
    return emitted, "max_tokens"


def self_test():
    # No MLX imports needed to test sequence lifecycle and token limits.
    calls = []
    def advance(previous):
        calls.append(previous)
        return previous + 1

    assert greedy_loop(10, advance, {13}, 8) == ([10, 11, 12], "eos")
    assert calls == [10, 11, 12]
    calls.clear()
    assert greedy_loop(10, advance, {13}, 2) == ([10, 11], "max_tokens")
    assert calls == [10]
    calls.clear()
    assert greedy_loop(13, advance, {13}, 8) == ([], "eos")
    assert calls == []
    print("Three greedy-loop tests passed.")


def eos_ids(*objects):
    ids = set()
    for obj in objects:
        if obj is None:
            continue
        value = obj.get("eos_token_id") if isinstance(obj, dict) else getattr(obj, "eos_token_id", None)
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, (list, tuple, set)):
            ids.update(int(x) for x in value)
    return ids


def run(args):
    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config, prepare_inputs

    print("Loading model", flush=True)
    model, processor = load(MODEL)
    lm = model.language_model
    tokenizer = getattr(processor, "tokenizer", processor)
    config = load_config(MODEL)
    prompt = apply_chat_template(processor, config, args.prompt, num_images=1)
    stop_ids = eos_ids(tokenizer, model.config, getattr(model.config, "text_config", None), lm.config, config)
    if not stop_ids:
        raise RuntimeError("No EOS token IDs found in model or tokenizer config.")
    print("EOS IDs:", sorted(stop_ids))

    t = perf_counter()
    inputs = prepare_inputs(
        processor,
        images=[str(args.image)],
        audio=None,
        prompts=prompt,
        image_token_index=model.config.image_token_id,
    )
    ids = inputs["input_ids"]
    pixels = inputs["pixel_values"]
    grid = inputs["image_grid_thw"]
    mask = inputs.get("attention_mask")
    if mask is None:
        mask = inputs.get("mask")
    if ids.shape[0] != 1:
        raise ValueError("Milestone 02 supports one request at a time.")
    if mask is not None and not bool(mx.all(mask == 1).item()):
        raise ValueError("Milestone 02 expects an unpadded input sequence.")
    mx.eval(ids, pixels, grid)
    mx.synchronize()
    prepare_ms = (perf_counter() - t) * 1000
    input_count = int(ids.shape[-1])
    print("Input shape:", ids.shape)
    print("Image grid:", grid.tolist())
    print("Visual placeholders:", int((ids == model.config.image_token_id).sum().item()))

    # One-time vision encoding and integration with the text embeddings.
    t = perf_counter()
    features = model.get_input_embeddings(
        input_ids=ids, pixel_values=pixels, mask=mask, image_grid_thw=grid
    )
    arrays = [features.inputs_embeds, features.position_ids, features.rope_deltas]
    deepstack = features.deepstack_visual_embeds
    if deepstack is not None:
        arrays.extend(deepstack.embeddings)
        arrays.append(deepstack.position_mask)
    mx.eval(*[a for a in arrays if isinstance(a, mx.array)])
    mx.synchronize()
    vision_ms = (perf_counter() - t) * 1000
    print("Combined embedding shape:", features.inputs_embeds.shape)

    # The library supplies architecture-specific cache objects. We own when
    # they are allocated, used, and released for this request.
    cache = make_prompt_cache(lm)
    print("Cache entries:", len(cache))
    print("Cache classes:", sorted({type(c).__name__ for c in cache}))
    del arrays, pixels, inputs

    def last_token(output):
        return int(mx.argmax(output.logits[0, -1, :]).item())

    # Prefill: run the complete multimodal input once, keeping K/V state.
    t = perf_counter()
    first = lm(
        ids,
        inputs_embeds=features.inputs_embeds,
        cache=cache,
        position_ids=features.position_ids,
        rope_deltas=features.rope_deltas,
        visual_pos_masks=features.visual_pos_masks,
        deepstack_visual_embeds=features.deepstack_visual_embeds,
        logits_to_keep=1,
    )
    first_id = last_token(first)
    mx.synchronize()
    prefill_ms = (perf_counter() - t) * 1000
    print("Logits shape:", first.logits.shape)
    print("First predicted token:", first_id, repr(tokenizer.decode([first_id])))
    print("First-layer cache offset after prefill:", cache[0].offset)

    # Keep the request's positional state. Drop the vision embeddings once
    # prefill is finished. The decode phase needs only new token IDs and KV.
    rope_deltas = features.rope_deltas
    del first, features, deepstack, ids
    decode_times = []

    def advance(previous_id):
        t = perf_counter()
        output = lm(
            mx.array([[previous_id]], dtype=mx.int32),
            cache=cache,
            rope_deltas=rope_deltas,
            logits_to_keep=1,
        )
        next_id = last_token(output)
        mx.synchronize()
        dt = (perf_counter() - t) * 1000
        decode_times.append(dt)
        print(f"  decode {len(decode_times):2d}: {next_id:6d} {tokenizer.decode([next_id])!r:20s} {dt:8.2f} ms")
        return next_id

    generated, reason = greedy_loop(first_id, advance, stop_ids, args.max_tokens)
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    print("\nCustom answer:", repr(answer))
    print("Token IDs:", generated)
    print("Finish reason:", reason)
    print(f"Input preparation: {prepare_ms:.2f} ms")
    print(f"Vision + embedding: {vision_ms:.2f} ms")
    print(f"Language prefill to first token: {prefill_ms:.2f} ms")
    print(f"Sum to first prediction: {prepare_ms + vision_ms + prefill_ms:.2f} ms")
    if decode_times:
        print(f"Median decode step: {statistics.median(decode_times):.2f} ms (includes EOS prediction if reached)")
    print("First-layer cache offset at finish:", cache[0].offset)

    # Release the custom request's cache before running the reference.
    del advance, cache
    mx.synchronize()
    mx.clear_cache()

    reference = generate(
        model, processor, prompt, [str(args.image)],
        max_tokens=args.max_tokens, temperature=0.0, verbose=False,
    )
    ref_answer = getattr(reference, "text", str(reference)).strip()
    print("\nReference prompt tokens:", getattr(reference, "prompt_tokens", None))
    print("Reference answer:", repr(ref_answer))
    print("Matches reference:", answer == ref_answer)
    if args.expected is not None:
        print("Matches known answer:", answer == args.expected)
    ref_count = getattr(reference, "prompt_tokens", None)
    same_count = ref_count is None or int(ref_count) == input_count
    print("Prompt token counts agree:", same_count if ref_count is not None else "unknown")
    if answer != ref_answer or not same_count:
        print("Investigate parity before building on this decoder.")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    parser.add_argument("--prompt", default=QUESTION)
    parser.add_argument("--expected")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.image.is_file():
        parser.error("Image file is missing. Put receipt.png next to this file or use --image.")
    if args.max_tokens < 1:
        parser.error("Use at least one output token.")
    if args.expected is None and args.image.name == "receipt.png" and args.prompt == QUESTION:
        args.expected = "135.60"
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
