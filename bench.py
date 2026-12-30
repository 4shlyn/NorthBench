"""Mac benchmark for Cohere North Micro Vision. Inference imports are lazy."""
import argparse
import json
import platform
import statistics
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, time_ns
from PIL import Image, ImageOps

MODEL = "mlx-community/North-Micro-Vision-Instruct-4bit"
SAMPLE = Path(__file__).with_name("receipt.png")
QUESTION = "What is the total including tax? Return only the number with two decimal places."

def trim(image, pad=32):
    # Keep dark ink and a safety border. Intended for white paper only.
    mask = image.convert("L").point(lambda p: 255 if p < 245 else 0)
    box = mask.getbbox()
    if not box:
        return image
    l, t, r, b = box
    return image.crop((max(0,l-pad), max(0,t-pad),
                       min(image.width,r+pad), min(image.height,b+pad)))

def trial(source, mode, target, infer, expected):
    start = perf_counter()
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if mode == "trim":
        image = trim(image)
    image.save(target)
    ready = perf_counter()
    result = infer(str(target))
    end = perf_counter()
    answer = getattr(result, "text", str(result)).strip()
    return dict(mode=mode, size=image.size, answer=answer,
                correct=None if expected is None else answer == expected.strip(),
                prepare_ms=round((ready-start)*1000,2),
                inference_ms=round((end-ready)*1000,2),
                total_ms=round((end-start)*1000,2),
                prompt_tokens=getattr(result,"prompt_tokens",None),
                output_tokens=getattr(result,"generation_tokens",None),
                peak_gb=getattr(result,"peak_memory",None))

def order(i):
    return ("original","trim") if i%2 == 0 else ("trim","original")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt", default=QUESTION)
    parser.add_argument("--expected")
    parser.add_argument("--runs", type=int, default=4)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Choose at least one measured pair.")
    source = args.image or SAMPLE
    with Image.open(source) as raw:
        raw.verify()
    expected = args.expected
    if args.image is None and args.prompt == QUESTION and expected is None:
        expected = "135.60"
    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    print("Loading", MODEL, flush=True)
    start = perf_counter()
    model, processor = load(MODEL)
    prompt = apply_chat_template(processor, load_config(MODEL), args.prompt, num_images=1)
    mx.synchronize()
    load_s = round(perf_counter()-start,2)
    print("Initialization including any download:", load_s, "s")

    def infer(filename):
        result = generate(model, processor, prompt, [filename],
                          max_tokens=32, temperature=0.0, verbose=False)
        mx.synchronize()
        return result

    out = Path("results")
    out.mkdir(exist_ok=True)
    log = out / f"run-{time_ns()}.jsonl"
    meta = dict(model=MODEL, os=platform.platform(), image=source.name,
                mlx_vlm=version("mlx-vlm"), mlx=version("mlx"), prompt=args.prompt,
                expected=expected, load_s=load_s)
    rows = []
    print("Results:",log)
    with tempfile.TemporaryDirectory() as tmp, log.open("x") as f:
        print(json.dumps(meta),file=f,flush=True)
        for i in range(args.runs+1):
            for mode in order(i):
                target = Path(tmp)/f"{mode}-{i}.png"
                row = trial(source,mode,target,infer,expected)
                target.unlink()
                row.update(pair=i,warmup=i==0)
                print(json.dumps(row,default=str),file=f,flush=True)
                print("warmup" if not i else i, mode, row["size"], row["total_ms"],
                      "ms", repr(row["answer"]), "match:",row["correct"],flush=True)
                if i:
                    rows.append(row)
    for mode in order(0):
        group = [r for r in rows if r["mode"]==mode]
        print(mode, "median total ms:",statistics.median(r["total_ms"] for r in group))
    if expected is not None and not all(r["correct"] for r in rows):
        print("At least one exact match failed. Inspect the answers before comparing speed.")

if __name__ == "__main__":
    main()
