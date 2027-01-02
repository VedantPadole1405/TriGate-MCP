"""Separate v3.1 Phase2 SLMAdapter factory; does not alter the v3 process."""
from __future__ import annotations
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

from .phase3_v3_bridge import RPC, Backend

WORKER = None


class ObservationRPC(RPC):
    def __init__(self):
        phase2_root = Path(__file__).resolve().parents[2]
        root = Path(os.environ.get("TRIGATE_PHASE3_ROOT", str(phase2_root.parent / "trigate_phase3"))).resolve()
        required = ("phase3_v3/slm_extractor.py", "phase3/stage3_extractor.py", "core/orchestrator.py")
        if not all((root / p).is_file() for p in required):
            raise FileNotFoundError(f"Set TRIGATE_PHASE3_ROOT to the original phase3 checkout: {root}")
        exe = os.environ.get("TRIGATE_PHASE3_PYTHON", sys.executable)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("OPENAI_API_KEY", None)
        env.update(PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
        self.proc = subprocess.Popen(
            [exe, "-u", str(Path(__file__).with_name("phase3_v31_worker.py"))], cwd=root,
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, encoding="utf-8", bufsize=1)
        try:
            self.request("ping")
        except BaseException:
            self.stop()
            raise


def get_worker():
    global WORKER
    if WORKER is None:
        WORKER = ObservationRPC()
    return WORKER


def stop_worker():
    global WORKER
    if WORKER is not None:
        WORKER.stop()
        WORKER = None


atexit.register(stop_worker)


class ObservationBackend(Backend):
    def __init__(self, full_catalog, path, top_k, ig_threshold):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.tools = []
        self.last_audit = {}
        self.worker = get_worker()
        specs = [{"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                 for t in full_catalog]
        self.closed = False
        self.meta = self.worker.request("init", catalog=specs, top_k=top_k, ig_threshold=ig_threshold)
        if not self.meta.get("variant", "").startswith("TriGate-SLM experimental v3.1"):
            self.worker.request("close")
            raise RuntimeError("Wrong backend loaded")
        self._save("slm_backend_metadata.json", self.meta)


def create_backend(*, full_catalog, path, top_k, ig_threshold):
    return ObservationBackend(full_catalog, path, top_k, ig_threshold)


def check():
    """Real local encoders, offline smoke, no OpenAI or labels exposed to memory."""
    w = get_worker()
    print(json.dumps(w.request("probe"), indent=2))
    spec = {"name": "book_trip", "description": "Book a trip for travelers to a destination",
            "inputSchema": {"type": "object", "properties": {
                "destination": {"type": "string"}, "travelers": {"type": "integer"}},
                "required": ["destination", "travelers"]}}
    meta = w.request("init", catalog=[spec], top_k=10, ig_threshold=.60)
    print("Variant:", meta["variant"])
    try:
        t = time()
        for i, message in enumerate(["My trip destination is Paris.", "There are five travelers.",
                                      "Actually only three travelers are going."]):
            res = w.request("add", text=message, now=t+i, tools=["book_trip"])
            assert not any(res["usage"].values())
            print(f"Write {i+1} observations:",
                  json.dumps(res["audit"]["v31_observations"], ensure_ascii=False))
        r = w.request("retrieve", text="Book my trip.", now=t+4, tools=["book_trip"])
        print("Added hints:", json.dumps(r["audit"]["v31_added_hints"], indent=2))
        print("Memory context:", json.dumps(r["context"], indent=2))
        snapshot = w.request("snapshot")
        print("Memory snapshot:", json.dumps(snapshot, indent=2))
        args = r["context"].get("tool_hints", {}).get("book_trip", {}).get("argument_hints", {})
        passed = args.get("destination") == "Paris" and args.get("travelers") == 3
        print("Expected smoke hints (not an official accuracy test):", "PASS" if passed else "NOT YET")
    finally:
        w.request("close")
        stop_worker()


if __name__ == "__main__":
    check()
