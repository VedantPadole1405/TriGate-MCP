from . import run_phase2 as runner
from . import run_slm_phase2_local as slm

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
    if path.name == "manifest.json":
        obj["settings"] = {
            **obj["settings"],
            "split": "all_usable"
        }
        obj["notes"].append(
            "All 372 usable cases, including development "
            "cases, for historical Phase 2 comparison."
        )
    return original_write(path, obj)

runner.select_cases = select_all
runner.write_json = write_manifest

if __name__ == "__main__":
    slm.main()
