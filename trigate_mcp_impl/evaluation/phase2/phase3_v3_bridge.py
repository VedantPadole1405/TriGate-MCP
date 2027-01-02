"""Phase2 SLMAdapter factory: persistent local v3 worker, isolated from Phase2 imports."""
from __future__ import annotations
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

PREFIX = "TRIGATE_V3_RPC "
WORKERS = {}


class RPC:
    def __init__(self, *, implementation_gates=False):
        phase2_root = Path(__file__).resolve().parents[2]
        root = Path(os.environ.get("TRIGATE_PHASE3_ROOT", str(phase2_root.parent / "trigate_phase3"))).resolve()
        required = ("phase3_v3/slm_extractor.py", "phase3/stage3_extractor.py", "core/orchestrator.py")
        if not all((root / p).is_file() for p in required):
            raise FileNotFoundError(f"Set TRIGATE_PHASE3_ROOT to the checked-out phase3 branch: {root}")
        exe = os.environ.get("TRIGATE_PHASE3_PYTHON", sys.executable)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("OPENAI_API_KEY", None)  # memory worker cannot use the common reader's token
        env.update(PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
        command = [exe, "-u", str(Path(__file__).with_name("phase3_v3_worker.py"))]
        if implementation_gates:
            command.append("--implementation-gates")
        self.proc = subprocess.Popen(
            command,
            cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, encoding="utf-8", bufsize=1,
        )
        try:
            ready = self.request("ping")
            if implementation_gates and Path(ready["gate_root"]).resolve() != phase2_root:
                raise RuntimeError("The worker did not load the implementation checkout's gates")
        except BaseException:
            self.stop()
            raise

    def request(self, op, **payload):
        if self.proc.poll() is not None:
            raise RuntimeError(f"v3 local worker exited with code {self.proc.returncode}")
        self.proc.stdin.write(json.dumps({"op": op, **payload}, ensure_ascii=False, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"v3 worker closed stdout. See traceback above; exit={self.proc.poll()}")
            if not line.startswith(PREFIX):
                print(line.rstrip(), file=sys.stderr)
                continue
            result = json.loads(line[len(PREFIX):])
            if not result["ok"]:
                raise RuntimeError(result["error"])
            return result["value"]

    def stop(self):
        if self.proc.poll() is None:
            try:
                # No blocking RPC on shutdown; terminate even if a case was interrupted.
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for fd in (self.proc.stdin, self.proc.stdout):
            if fd is not None:
                fd.close()


def get_worker(*, implementation_gates=False):
    if implementation_gates not in WORKERS:
        WORKERS[implementation_gates] = RPC(implementation_gates=implementation_gates)
    return WORKERS[implementation_gates]


def stop_worker():
    for worker in WORKERS.values():
        worker.stop()
    WORKERS.clear()


atexit.register(stop_worker)


class Backend:
    def __init__(self, full_catalog, path, top_k, ig_threshold, *, implementation_gates=False):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.tools = []
        self.last_audit = {}
        self.worker = get_worker(implementation_gates=implementation_gates)
        specs = [{"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                 for t in full_catalog]
        self.closed = False
        self.meta = self.worker.request("init", catalog=specs, top_k=top_k, ig_threshold=ig_threshold)
        self._save("slm_backend_metadata.json", self.meta)

    def _save(self, name, value):
        (self.path / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

    def set_tools(self, tools):
        self.tools = [t.name for t in tools]

    def add(self, msg, now):
        result = self.worker.request("add", text=msg, now=now, tools=self.tools)
        self.last_audit = result["audit"]
        return result["usage"]

    def retrieve(self, query, now):
        result = self.worker.request("retrieve", text=query, now=now, tools=self.tools)
        self.last_audit = result["audit"]
        return result["context"], result["usage"]

    def snapshot(self):
        return self.worker.request("snapshot")

    def close(self):
        if self.closed:
            return
        try:
            self._save("slm_backend_metrics.json", self.snapshot())
        finally:
            self.worker.request("close")
            self.closed = True


def create_backend(*, full_catalog, path, top_k, ig_threshold):
    return Backend(full_catalog, path, top_k, ig_threshold)


def create_impl_backend(*, full_catalog, path, top_k, ig_threshold):
    return Backend(full_catalog, path, top_k, ig_threshold, implementation_gates=True)


def check():
    """No API calls. Real local models + real v3 memory on a tiny dev fixture."""
    w = get_worker()
    print(json.dumps(w.request("probe"), indent=2))
    spec = {"name": "book_trip", "description": "Book a trip for travelers to a destination",
            "inputSchema": {"type": "object", "properties": {"destination": {"type": "string"},
            "travelers": {"type": "integer"}}, "required": ["destination", "travelers"]}}
    w.request("init", catalog=[spec], top_k=10, ig_threshold=.60)
    try:
        t = time()
        for i, msg in enumerate(["My trip destination is Paris.", "There are five travelers.",
                                 "Actually only three travelers are going."]):
            result = w.request("add", text=msg, now=t+i, tools=["book_trip"])
            assert result["usage"] == dict(internal_input_tokens=0, internal_output_tokens=0, internal_model_calls=0)
            print(f"Local write {i+1}: {result['audit']['v3_stats']['candidates_emitted']} candidates")
        result = w.request("retrieve", text="Book my trip.", now=t+4, tools=["book_trip"])
        print("Memory context:", json.dumps(result["context"], indent=2))
        print("Snapshot:", json.dumps(w.request("snapshot"), indent=2))
        print("Local integration smoke completed (not an accuracy test).")
    finally:
        w.request("close")
        stop_worker()


if __name__ == "__main__":
    check()
