"""Replay completed v3 evaluation with v3.1 only, exact original Phase2 reader/scorer."""
from __future__ import annotations
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from . import run_slm_phase2 as replay

FACTORY = "evaluation.phase2.phase3_v31_bridge:create_backend"
ARM = "TriGate-SLM-v3.1"


def main():
    # Let the original replay CLI own the full parser and all validation.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--baseline-run", type=Path)
    pre.add_argument("--backend")
    opts, _ = pre.parse_known_args()
    if opts.backend and opts.backend != FACTORY:
        pre.error("This launcher accepts only the v3.1 backend")
    if opts.baseline_run and "--help" not in sys.argv and "-h" not in sys.argv:
        manifest = json.loads((opts.baseline_run / "manifest.json").read_text(encoding="utf-8-sig"))
        if manifest.get("status") != "complete":
            pre.error("Use a fully completed v3 baseline; do not replay a running or failed evaluation")
        if manifest.get("settings", {}).get("arms") != ["TriGate-SLM"]:
            pre.error("Expected the original SLM-only v3 baseline")
        if manifest.get("slm_factory") != "evaluation.phase2.phase3_v3_bridge:create_backend":
            pre.error("Expected a run made by run_slm_phase2_local or run_slm_phase2_all")
    old_arm, old_write = replay.ARM, replay.write_json

    def write(path, obj):
        if Path(path).name == "manifest.json":
            obj["protocol"] = obj.get("router_protocol", "phase2") + "+phase3_v31_delayed_observation_replay"
            obj["slm_variant"] = ARM
            obj["v31_source_sha256"] = {
                f.name: sha256(f.read_bytes()).hexdigest()
                for f in (Path(__file__), Path(__file__).with_name("phase3_v31_bridge.py"),
                          Path(__file__).with_name("phase3_v31_worker.py"))}
            note = ("Experimental v3.1 typed observation sidecar; replayed v3 routes, original Phase2 reader/scorer, "
                    "no additional generative memory calls; revised memory storage counts include observation records. "
                    "Not a fresh held-out evaluation if v3 outcomes informed the design.")
            if note not in obj.get("notes", []):
                obj.setdefault("notes", []).append(note)
        return old_write(path, obj)

    replay.ARM, replay.write_json = ARM, write
    if opts.backend is None:
        sys.argv.extend(["--backend", FACTORY])
    try:
        replay.main()
    finally:
        replay.ARM, replay.write_json = old_arm, old_write
        from .phase3_v31_bridge import stop_worker
        stop_worker()


if __name__ == "__main__":
    main()
