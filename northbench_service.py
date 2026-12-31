"""NorthBench 09: persistent local inference API with a live KV-budgeted queue.

One worker owns MLX and the loaded vision-language model. HTTP handlers only
validate/queue requests and read state. New jobs are planned in small windows,
then admitted as profiled KV memory permits. GPUGroup and Planner are the
verified inference components from milestones 07/08.

Local development server only: binds loopback, no authentication, TLS,
durable job storage, token streaming or production OOM guarantee.
"""
import argparse
import base64
import binascii
from collections import OrderedDict, deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter, sleep
import traceback
from urllib.error import HTTPError
from urllib.request import Request as HTTPRequest, urlopen
from uuid import uuid4

from northbench_requests import Job, Request, Runner, MIB, mib
from northbench_adaptive import plan_groups
from northbench_scheduler import GPUGroup, Profile, Spec, Live
from northbench_planner import input_length, verify_probe

MAX_IMAGE_BYTES = 4 * MIB
MAX_BODY_BYTES = 6 * MIB
MAX_PIXELS = 4_194_304
MAX_PROMPT_CHARS = 8192
MAX_TOKENS = 256
MAX_INPUT_TOKENS = 4096
TERMINAL = {"completed", "failed"}


def now_ms():
    return perf_counter() * 1000


class APIError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Submission:
    id: str
    prompt: str
    image: bytes
    cap: int
    submitted_ms: float


def validate_request(data):
    if not isinstance(data, dict):
        raise APIError(400, "Expected a JSON object")
    if set(data) - {"prompt", "image_base64", "max_tokens"}:
        raise APIError(400, "Unknown request fields")
    prompt = data.get("prompt")
    encoded = data.get("image_base64")
    cap = data.get("max_tokens", 96)
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise APIError(400, "prompt must be nonempty and at most 8192 characters")
    if not isinstance(encoded, str) or not encoded or len(encoded) > 4*((MAX_IMAGE_BYTES+2)//3):
        raise APIError(400, "image_base64 is required and must encode at most 4 MiB")
    if type(cap) is not int or not 1 <= cap <= MAX_TOKENS:
        raise APIError(400, f"max_tokens must be an integer from 1 to {MAX_TOKENS}")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise APIError(400, "Invalid base64 image")
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise APIError(413, "Image exceeds 4 MiB or is empty")
    return prompt, raw, cap


class Registry:
    """Bounded in-memory request registry; no model/device calls under lock."""
    def __init__(self, capacity, max_pending, history):
        self.capacity = capacity
        self.limit = max_pending
        self.history = history
        self.lock = Lock()
        self.incoming = Queue()
        self.records = OrderedDict()
        self.finished = deque()
        self.pending = 0
        self.state = "starting"
        self.error = None
        self.counters = dict(accepted=0, rejected=0, completed=0, failed=0,
                             decode_forwards=0, predicted_rows=0)
        self.memory = dict(reserved_bytes=0, kv_bytes=0, peak_reserved_bytes=0,
                           peak_kv_bytes=0, active_groups=0, active_rows=0)

    def health(self):
        with self.lock:
            return dict(status=self.state, error=self.error)

    def set_health(self, state, error=None):
        with self.lock:
            self.state, self.error = state, error

    def submit(self, prompt, raw, cap):
        with self.lock:
            if self.state != "ready":
                self.counters["rejected"] += 1
                raise APIError(503, "Inference worker is not ready")
            if self.pending >= self.limit:
                self.counters["rejected"] += 1
                raise APIError(429, "Request queue is full")
            ident = uuid4().hex
            sent = now_ms()
            self.records[ident] = dict(id=ident, status="queued", submitted_ms=sent)
            self.pending += 1
            self.counters["accepted"] += 1
            self.incoming.put_nowait(Submission(ident, prompt, raw, cap, sent))
            return ident

    def update(self, ident, status=None, **fields):
        with self.lock:
            record = self.records.get(ident)
            if record is None or record["status"] in TERMINAL:
                return
            record.update(fields)
            if status is not None:
                record["status"] = status

    def terminal(self, ident, status, **fields):
        if status not in TERMINAL:
            raise ValueError("Expected terminal status")
        with self.lock:
            record = self.records.get(ident)
            if record is None or record["status"] in TERMINAL:
                return
            record.update(fields)
            record["status"] = status
            record.setdefault("latency_ms", round(now_ms()-record["submitted_ms"], 2))
            self.pending -= 1
            self.counters[status] += 1
            self.finished.append(ident)
            while len(self.finished) > self.history:
                old = self.finished.popleft()
                self.records.pop(old, None)

    def get(self, ident):
        with self.lock:
            record = self.records.get(ident)
            if record is None:
                return None
            copy = dict(record)
            copy.pop("submitted_ms", None)
            return copy

    def submit_time(self, ident):
        with self.lock:
            return self.records[ident]["submitted_ms"]

    def fail_all(self, reason):
        with self.lock:
            names = [ident for ident,r in self.records.items() if r["status"] not in TERMINAL]
        for ident in names:
            self.terminal(ident, "failed", error=reason)

    def update_memory(self, reserved, actual, groups, rows):
        with self.lock:
            self.memory.update(reserved_bytes=reserved, kv_bytes=actual,
                               active_groups=groups, active_rows=rows)
            self.memory["peak_reserved_bytes"] = max(self.memory["peak_reserved_bytes"], reserved)
            self.memory["peak_kv_bytes"] = max(self.memory["peak_kv_bytes"], actual)

    def count_forward(self, calls, rows):
        with self.lock:
            self.counters["decode_forwards"] += calls
            self.counters["predicted_rows"] += rows

    def metrics(self):
        with self.lock:
            counts = CounterLike(r["status"] for r in self.records.values())
            return dict(status=self.state, budget_bytes=self.capacity, pending=self.pending,
                        pending_limit=self.limit, states=counts,
                        **self.counters, **self.memory)


def CounterLike(items):
    # Plain JSON-friendly dict.
    result = {}
    for item in items:
        result[item] = result.get(item, 0) + 1
    return result


class Backend:
    """Only the worker thread may invoke this object."""
    def __init__(self, temp, headroom, batching):
        from PIL import Image, ImageDraw
        self.temp = Path(temp)
        self.batching = batching
        self.runner = Runner()
        self.stop_ids = self.runner.stop_ids
        self.paths = {}
        probe = self.temp / "layout_probe.png"
        image = Image.new("RGB", (256, 256), "white")
        ImageDraw.Draw(image).text((30, 100), "LAYOUT PROBE", fill="black")
        image.save(probe)
        self.planner, _, _ = verify_probe(
            self.runner, Job("layout-probe", probe, "Describe this image briefly.", ""), headroom)

    def prepare_job(self, item):
        from PIL import Image, ImageOps
        path = self.temp / (item.id + ".png")
        self.paths[item.id] = path
        # Validate before fully decoding pixels. A private copy is immutable
        # for the lifetime of the request. No arbitrary local paths via HTTP.
        try:
            with Image.open(BytesIO(item.image)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Only PNG, JPEG, and WebP are supported")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Animated images are not supported")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image exceeds the 4-megapixel limit")
                ImageOps.exif_transpose(image).convert("RGB").save(path)
        except (Image.DecompressionBombError, SyntaxError) as exc:
            raise ValueError("Invalid or excessively large image") from exc
        job = Job(item.id, path, item.prompt, "")
        length = input_length(self.runner, job)
        if length > MAX_INPUT_TOKENS:
            raise ValueError(f"Input exceeds {MAX_INPUT_TOKENS} tokens")
        profile = self.planner.estimate([length], [item.cap])
        return Request(job, 0, item.cap, input_tokens=length), profile

    def plan(self, items, registry):
        rows, individual = [], {}
        for item in items:
            registry.update(item.id, "planning")
            try:
                row, profile = self.prepare_job(item)
                if profile.startup_bytes > registry.capacity:
                    raise ValueError(f"Needs {mib(profile.startup_bytes)}; budget is {mib(registry.capacity)}")
            except (ValueError, OSError) as exc:
                registry.terminal(item.id, "failed", error=str(exc))
                self.cleanup(item.id)
                continue
            rows.append(row)
            individual[row.job.name] = Spec([row.job], [row.limit], profile)
            registry.update(item.id, "waiting", input_tokens=row.input_tokens,
                            singleton_reservation_bytes=profile.startup_bytes)
        specs = []
        if self.batching:
            for group in plan_groups(rows):
                names = [r.job.name for r in group.rows]
                if len(names) > 1:
                    profile = self.planner.estimate([r.input_tokens for r in group.rows],
                                                    [r.limit for r in group.rows])
                    if profile.startup_bytes <= registry.capacity:
                        specs.append(Spec([r.job for r in group.rows],
                                          [r.limit for r in group.rows], profile))
                        continue
                specs.extend(individual[name] for name in names)
        else:
            specs = list(individual.values())
        # Bound reservation memo growth across long-running, diverse workloads.
        if len(self.planner.memo) > 128:
            self.planner.memo.clear()
        return specs

    def make(self, spec):
        return GPUGroup(self.runner, spec.jobs, spec.caps, self.stop_ids, now_ms,
                        spec.profile.input_tokens)

    def answer(self, state):
        return self.runner.tokenizer.decode(state.produced, skip_special_tokens=True).strip()

    def cleanup(self, ident):
        path = self.paths.pop(ident, None)
        if path is not None:
            path.unlink(missing_ok=True)


class Worker:
    """Live admission loop. Incoming requests need not wait for a cohort to drain."""
    def __init__(self, registry, factory, window, collection_ms):
        self.registry = registry
        self.factory = factory
        self.window = window
        self.collection_ms = collection_ms
        self.stop = Event()
        self.thread = Thread(target=self.run, name="northbench-model-worker", daemon=True)
        self.active = []
        self.waiting = deque()

    def start(self):
        self.thread.start()

    def collect(self, idle):
        queue = self.registry.incoming
        try:
            first = queue.get(timeout=0.05) if idle else queue.get_nowait()
        except Empty:
            return []
        items = [first]
        deadline = now_ms() + self.collection_ms
        while len(items) < self.window and not self.stop.is_set():
            try:
                # If decoding is active, do not deliberately pause it to
                # fill a batch. Only an idle worker waits for a short window.
                remaining = max(0.0, (deadline-now_ms())/1000)
                next_item = queue.get(timeout=remaining) if idle and remaining > 0 else queue.get_nowait()
                items.append(next_item)
            except Empty:
                break
        return items

    def reserved(self):
        return sum(item.reserved for item in self.active)

    def check(self, operation):
        total = 0
        rows = 0
        for item in self.active:
            amount = item.runtime.size()
            if amount > item.reserved:
                raise RuntimeError(f"KV profile miss at {operation}: {mib(amount)} > {mib(item.reserved)}")
            total += amount
            rows += len(item.runtime.rows)
        promised = self.reserved()
        if not 0 <= total <= promised <= self.registry.capacity:
            raise RuntimeError(f"KV budget invariant violated at {operation}")
        self.registry.update_memory(promised, total, len(self.active), rows)

    def admit_one(self, backend):
        if not self.waiting:
            return False
        spec = self.waiting[0]
        if spec.profile.startup_bytes > self.registry.capacity:
            raise RuntimeError("Planner returned an impossible group")
        if self.reserved() + spec.profile.startup_bytes > self.registry.capacity:
            return False
        self.waiting.popleft()
        runtime = backend.make(spec)
        item = Live(spec, runtime, spec.profile.startup_bytes)
        self.active.append(item)
        admitted = now_ms()
        for name in spec.names:
            self.registry.update(name, "prefilling",
                                 queue_wait_ms=round(admitted-self.registry.submit_time(name), 2),
                                 group_size=len(spec.jobs),
                                 startup_reservation_bytes=spec.profile.startup_bytes)
        self.check("admit")
        print("ADMIT", spec.names, mib(self.reserved()), "/", mib(self.registry.capacity), flush=True)
        runtime.prepare(self.check)
        item.reserved = spec.profile.running_bytes
        self.check("ready")
        for name in spec.names:
            self.registry.update(name, "running",
                first_prediction_ms=round(runtime.first_times[name]-self.registry.submit_time(name), 2),
                running_reservation_bytes=item.reserved)
        return True

    def decode_tick(self, backend):
        for item in list(self.active):
            before_calls, before_rows = item.runtime.calls, item.runtime.predictions
            finished = item.runtime.tick(self.check)
            self.registry.count_forward(item.runtime.calls-before_calls,
                                        item.runtime.predictions-before_rows)
            if not item.runtime.alive:
                item.runtime.close()
                self.active.remove(item)
                self.check("release")
                print("RELEASE", item.spec.names, mib(self.reserved()), flush=True)
            for state in finished:
                name = state.job.name
                self.registry.terminal(name, "completed",
                                       answer=backend.answer(state),
                                       token_ids=list(state.produced),
                                       finish_reason=state.finish,
                                       output_tokens=len(state.produced),
                                       latency_ms=round(item.runtime.finish_times[name]-
                                                        self.registry.submit_time(name), 2))
                backend.cleanup(name)

    def run(self):
        backend = None
        try:
            with TemporaryDirectory(prefix="northbench-service-") as temp:
                try:
                    backend = self.factory(temp)
                    self.registry.set_health("ready")
                    print("NorthBench worker ready", flush=True)
                    while not self.stop.is_set():
                        # Keep the admission queue bounded by the shared
                        # pending limit. At most one new group prefill per tick.
                        if not self.waiting:
                            items = self.collect(idle=not self.active)
                            if items:
                                self.waiting.extend(backend.plan(items, self.registry))
                        self.admit_one(backend)
                        if self.active:
                            self.decode_tick(backend)
                        elif self.waiting:
                            raise RuntimeError("Scheduler stalled on impossible group")
                finally:
                    # Stop accepting before draining pending state.
                    self.registry.set_health("stopping")
                    for item in self.active:
                        try:
                            item.runtime.close()
                        except Exception:
                            traceback.print_exc()
                    self.active.clear()
                    self.registry.update_memory(0, 0, 0, 0)
        except Exception:
            print("Worker failed closed:", flush=True)
            traceback.print_exc()
            self.registry.set_health("failed", "Model worker failed; review server log and restart")
            self.registry.fail_all("Inference worker failed")
        else:
            self.registry.set_health("stopped")
            self.registry.fail_all("Inference service stopped")
        finally:
            while True:
                try:
                    self.registry.incoming.get_nowait()
                except Empty:
                    break
            self.waiting.clear()


def handler_for(registry):
    class Handler(BaseHTTPRequestHandler):
        server_version = "NorthBench/0.1"
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def respond(self, status, value):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/healthz":
                result = registry.health()
                self.respond(200 if result["status"] == "ready" else 503, result)
            elif self.path == "/metrics":
                self.respond(200, registry.metrics())
            elif self.path.startswith("/v1/jobs/"):
                ident = self.path.removeprefix("/v1/jobs/")
                record = registry.get(ident)
                self.respond(200, record) if record else self.respond(404, {"error": "Unknown or expired job"})
            else:
                self.respond(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/v1/jobs":
                self.respond(404, {"error": "Not found"})
                return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise APIError(415, "Content-Type must be application/json")
                if self.headers.get("Transfer-Encoding") is not None:
                    raise APIError(400, "Chunked uploads are not supported")
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    raise APIError(400, "Invalid Content-Length")
                if length <= 0:
                    raise APIError(400, "Request body is required")
                if length > MAX_BODY_BYTES:
                    raise APIError(413, "Request exceeds the body limit")
                try:
                    body = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeError):
                    raise APIError(400, "Malformed JSON")
                prompt, image, cap = validate_request(body)
                ident = registry.submit(prompt, image, cap)
                self.respond(202, {"id": ident, "status": "queued", "status_url": "/v1/jobs/"+ident})
            except APIError as exc:
                self.respond(exc.status, {"error": exc.message})
            except (TimeoutError, OSError):
                self.respond(408, {"error": "Request read failed or timed out"})
    return Handler


def request_json(base, path, body=None, timeout=10):
    payload = None if body is None else json.dumps(body).encode()
    req = HTTPRequest(base+path, data=payload,
                      headers={"Content-Type": "application/json"} if payload else {})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


def demo(base, image, copies):
    from PIL import Image
    from bench import trim
    original = base64.b64encode(image.read_bytes()).decode("ascii")
    with Image.open(image) as im:
        buffer = BytesIO()
        trim(im.convert("RGB")).save(buffer, format="PNG")
    smaller = base64.b64encode(buffer.getvalue()).decode("ascii")
    tasks = [
        ("A", original, "Transcribe all visible text on the receipt, line by line."),
        ("B", smaller, "List the items, their individual prices, and the final total in JSON."),
        ("C", smaller, "Describe the receipt and explain how the total is calculated."),
    ]
    # Submit a burst without waiting for predictions. The real server queue
    # sees new requests arriving independently, then groups compatible ones.
    expected = {}
    begin = now_ms()
    for i in range(copies):
        for label, encoded, prompt in tasks:
            code, result = request_json(base, "/v1/jobs",
                dict(prompt=prompt, image_base64=encoded, max_tokens=96))
            if code != 202:
                raise RuntimeError(f"Submission returned {code}: {result}")
            name = f"{label}{i+1}"
            expected[result["id"]] = name
            print("Queued", name, result["id"], flush=True)
    pending = set(expected)
    records = {}
    deadline = now_ms() + 180_000
    while pending:
        if now_ms() > deadline:
            raise TimeoutError("Timed out waiting for jobs")
        for ident in list(pending):
            code, result = request_json(base, "/v1/jobs/"+ident)
            if code != 200:
                raise RuntimeError(f"Status returned {code}: {result}")
            if result["status"] in TERMINAL:
                pending.remove(ident)
                name = expected[ident]
                records[name] = result
                print(f"{name}: {result['status']} | group {result.get('group_size')} | "
                      f"wait {result.get('queue_wait_ms')} ms | "
                      f"first {result.get('first_prediction_ms')} ms | "
                      f"latency {result.get('latency_ms')} ms | {result.get('answer', result.get('error'))!r}",
                      flush=True)
        if pending:
            sleep(0.2)
    _, metrics = request_json(base, "/metrics")
    # Repeat copies of the same prompt must agree. This isn't a general
    # accuracy claim; earlier milestones compared solo and batch token IDs.
    parity = True
    for label, _, _ in tasks:
        ref = records[label+"1"]
        parity = parity and ref["status"] == "completed" and all(
            records[f"{label}{i+1}"]["status"] == "completed" and
            records[f"{label}{i+1}"].get("token_ids") == ref.get("token_ids") and
            records[f"{label}{i+1}"].get("finish_reason") == ref.get("finish_reason")
            for i in range(copies))
    print("\n--- SERVICE DEMO ---")
    print(f"Wall time {now_ms()-begin:.1f} ms, requests {len(expected)}")
    print("All repeated outputs match:", parity)
    print("Server metrics (lifetime):", json.dumps(metrics, indent=2))
    return 0 if parity else 1


def self_test():
    """Run a real HTTP round trip with a deterministic simulated GPU worker."""
    allow_decode = Event()

    class FakeRuntime:
        def __init__(self, spec):
            self.spec = spec
            self.rows = []
            self.first_times, self.finish_times = {}, {}
            self.calls = self.predictions = 0
            self.mem = 0
            self.ticks = 0
        @property
        def alive(self):
            return bool(self.rows)
        def size(self):
            return self.mem
        def prepare(self, check):
            self.rows = [Request(j, 0, c, input_tokens=10) for j,c in zip(self.spec.jobs, self.spec.caps)]
            self.mem = self.spec.profile.startup_bytes
            for row in self.rows:
                self.first_times[row.job.name] = now_ms()
            check("fake_merge")
            self.mem = self.spec.profile.running_bytes
        def tick(self, check):
            assert allow_decode.wait(timeout=3), "test decode gate timed out"
            self.ticks += 1
            sleep(0.02)
            if self.ticks < 3:
                self.calls += 1
                self.predictions += len(self.rows)
                check("fake_decode")
                return []
            result, self.rows = self.rows, []
            for s in result:
                s.produced = [7, 8]
                s.finish = "eos"
                self.finish_times[s.job.name] = now_ms()
            self.mem = 0
            check("fake_finish")
            return result
        def close(self):
            self.rows = []
            self.mem = 0

    class FakeBackend:
        def plan(self, items, registry):
            jobs = [Job(item.id, Path("fake"), item.prompt, "") for item in items]
            for job in jobs:
                registry.update(job.name, "waiting", input_tokens=10)
            return [Spec(jobs[i:i+2], [8]*len(jobs[i:i+2]),
                         Profile(8, 6, 8, 6, (10,)*len(jobs[i:i+2])))
                    for i in range(0,len(jobs),2)]
        def make(self, spec):
            return FakeRuntime(spec)
        def answer(self, state):
            return "ok"
        def cleanup(self, ident):
            pass

    registry = Registry(10, max_pending=3, history=8)
    worker = Worker(registry, lambda temp: FakeBackend(), window=3, collection_ms=120)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(registry))
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    worker.start()
    base = "http://127.0.0.1:"+str(server.server_port)
    try:
        deadline = now_ms()+3000
        while request_json(base,"/healthz")[0] != 200:
            assert now_ms() < deadline
            sleep(.01)
        code, _ = request_json(base,"/v1/jobs",{"prompt":""})
        assert code == 400, code
        ids = []
        for _ in range(3):
            code,res = request_json(base,"/v1/jobs",{
                "prompt":"test","image_base64":base64.b64encode(b"fake").decode(),"max_tokens":8})
            assert code == 202, res
            ids.append(res["id"])
        code, _ = request_json(base,"/v1/jobs",{
            "prompt":"overflow","image_base64":"Zg==","max_tokens":8})
        assert code == 429, code
        allow_decode.set()
        deadline = now_ms()+3000
        while True:
            records = [request_json(base,"/v1/jobs/"+ident)[1] for ident in ids]
            if all(r["status"] in TERMINAL for r in records):
                break
            assert now_ms() < deadline, records
            sleep(.02)
        assert all(r["status"]=="completed" and r["answer"]=="ok" for r in records), records
        _, metrics = request_json(base,"/metrics")
        assert metrics["completed"] == 3 and metrics["pending"] == 0, metrics
        assert metrics["peak_kv_bytes"] <= 10 and metrics["reserved_bytes"] == 0, metrics
        assert metrics["decode_forwards"] == 4 and metrics["predicted_rows"] == 6, metrics
        print("PASS: HTTP submission, validation, backpressure, grouping, live admission, "
              "KV boundary budget, completion, metrics and cleanup")
    finally:
        allow_decode.set()
        worker.stop.set()
        server.shutdown()
        server.server_close()
        worker.thread.join(timeout=5)
        thread.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    serve = subs.add_parser("serve")
    serve.add_argument("--port", type=int, default=8081)
    serve.add_argument("--budget-mib", type=int, default=220)
    serve.add_argument("--headroom-mib", type=int, default=8)
    serve.add_argument("--window", type=int, default=3)
    serve.add_argument("--collection-ms", type=int, default=100)
    serve.add_argument("--max-pending", type=int, default=16)
    serve.add_argument("--history", type=int, default=128)
    serve.add_argument("--solo", action="store_true", help="Disable grouping; same live memory admission")
    client = subs.add_parser("demo")
    client.add_argument("--port", type=int, default=8081)
    client.add_argument("--copies", type=int, default=2)
    client.add_argument("--image", type=Path, default=Path(__file__).with_name("receipt.png"))
    subs.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return 0
    if args.command == "demo":
        if args.copies < 1 or not args.image.is_file():
            parser.error("Use positive copies and an existing receipt image")
        return demo("http://127.0.0.1:"+str(args.port), args.image, args.copies)
    if (min(args.budget_mib,args.window,args.max_pending,args.history) < 1
            or args.headroom_mib < 0 or args.collection_ms < 0 or not 1 <= args.port <= 65535):
        parser.error("Invalid server limits")
    registry = Registry(args.budget_mib*MIB, args.max_pending, args.history)
    worker = Worker(registry, lambda temp: Backend(temp, args.headroom_mib, not args.solo),
                    args.window, args.collection_ms)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(registry))
    server.daemon_threads = True
    worker.start()
    print(f"Listening on http://127.0.0.1:{args.port} "
          f"({mib(registry.capacity)} KV budget); wait for worker ready.", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nStopping NorthBench...")
    finally:
        server.server_close()
        worker.stop.set()
        worker.thread.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
