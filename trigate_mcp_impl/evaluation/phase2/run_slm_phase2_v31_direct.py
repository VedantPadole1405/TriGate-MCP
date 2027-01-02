from pathlib import Path
from hashlib import sha256

from . import run_phase2 as runner
from . import run_slm_phase2_local as slm
from .phase3_v31_bridge import create_backend, stop_worker

original_write = runner.write_json

def select_all(cases, split, excluded):
    if excluded:
        raise ValueError("Unexpected case exclusions")

    if len(cases) != 372:
        raise ValueError(
            f"Expected 372 usable cases, found {len(cases)}"
        )

    return cases, {
        "split": "all_usable",
        "selected": len(cases),
        "development_included": True
    }

def write_manifest(path, obj):
    if Path(path).name == "manifest.json":
        obj["settings"] = {
            **obj["settings"],
            "split": "all_usable"
        }
        obj["protocol"] = (
            obj["router_protocol"] + "+phase3_v31_direct"
        )
        obj["slm_factory"] = (
            "evaluation.phase2.phase3_v31_bridge:create_backend"
        )
        obj["routing_replayed"] = False
        obj["slm_notes"] = [
            "Experimental v3.1 typed observation memory.",
            "Original Phase 2 reader and scorer.",
            "Fresh routing traces; all 372 usable cases.",
            "Zero generative calls inside memory worker."
        ]
        obj["v31_source_sha256"] = {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("phase3_v31_*.py")
        }

    return original_write(path, obj)

runner.select_cases = select_all
runner.write_json = write_manifest

slm.ARM = "TriGate-SLM-v3.1"
slm.create_backend = create_backend
slm.stop_worker = stop_worker

if __name__ == "__main__":
    slm.main()
