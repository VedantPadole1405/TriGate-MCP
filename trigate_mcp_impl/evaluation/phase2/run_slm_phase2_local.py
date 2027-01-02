"""Run only Phase3 TriGate-SLM v3 using existing Phase2 runner. No archived baseline required."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path

from . import run_phase2 as runner
from .slm_adapter import ARM, create_slm
from .phase3_v3_bridge import create_backend, stop_worker


def main():
    # Reuse the original CLI, routing, reader, run_case, scorer and summaries.
    if not isinstance(runner.ARMS, (tuple, list)):
        raise RuntimeError("Unsupported Phase2 runner ARMS contract")
    runner.ARMS = (ARM,)
    runner.DEFAULT_ARMS = (ARM,)
    original_create, original_write = runner.create, runner.write_json

    async def create(arm, p1, client, args, tools, path):
        if arm != ARM:
            raise RuntimeError("SLM-only launcher refuses other arms")
        return await create_slm(create_backend, args, tools, path)

    def write(path, obj):
        if Path(path).name == "manifest.json":
            obj["protocol"] = obj["router_protocol"] + "+phase3_v3_slm_local"
            obj["slm_factory"] = "evaluation.phase2.phase3_v3_bridge:create_backend"
            obj["routing_replayed"] = False
            obj["slm_integration_sha256"] = {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("phase3_v3_*.py")
            }
            obj["slm_integration_sha256"][Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
            obj["slm_notes"] = [
                "Only TriGate-SLM runs. New shared Phase2 router traces generated; not an archived paired replay.",
                "Phase3 native v3 fused write extraction, gates and hybrid retrieval; Phase2 source-linked cases and common reader/scorer.",
                "Frozen Phase2 schemas; native v3 canonical keys and internal write shortlist; Phase2 query shortlist.",
                "No Phase3 post-reader grounding/fill; no modification of Phase2 score.",
                "Zero generative LLM calls inside v3 memory. Phase2 router and common reader still use model APIs.",
                "See case-local slm_backend_metadata.json for Phase3 commit, encoder devices and architecture settings.",
            ]
        return original_write(path, obj)

    runner.create = create
    runner.write_json = write
    try:
        runner.main()
    finally:
        runner.create, runner.write_json = original_create, original_write
        stop_worker()


if __name__ == "__main__":
    main()
