"""Optional A/B harness utilities. Does not generate synthetic benchmark scores."""
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping
import csv
from trigate import GateConfig, TriGateEngine, text


# Full factorial: flags are ordered (Input, Forget, Output).
GATE_MODES = {
    "ungated":    (False, False, False),
    "IG_only":    (True,  False, False),
    "FG_only":    (False, True,  False),
    "OG_only":    (False, False, True),
    "without_IG": (False, True,  True),
    "without_FG": (True,  False, True),
    "without_OG": (True,  True,  False),
    "gated":      (True,  True,  True),
}


def config_for(mode: str, *, base: GateConfig | None = None) -> GateConfig:
    cfg = base if base is not None else GateConfig()
    # Keep the eight factorial conditions separate from the two controls.
    mode = {"only_IG": "IG_only", "only_FG": "FG_only", "only_OG": "OG_only"}.get(mode, mode)
    if mode == "rules_only":
        flags = GATE_MODES["gated"]
    elif mode == "no_memory":
        flags = GATE_MODES["ungated"]
    elif mode in GATE_MODES:
        flags = GATE_MODES[mode]
    else:
        raise ValueError(f"Unknown experiment mode {mode}")
    return replace(
        cfg,
        enable_IG=flags[0],
        enable_FG=flags[1],
        enable_OG=flags[2],
        rules_only=(mode == "rules_only"),
        no_memory=(mode == "no_memory"),
    )

def make_engine(mode, embed, policy, *, base=None):
    # Always creates a separate store. Replay initial history identically in each arm.
    return TriGateEngine(embed,policy,config_for(mode,base=base))


COLUMNS=('case_id','mode','status','tool_selection_correct','argument_exact_match',
         'task_success','clarifications','tool_calls','discovery_ms','extraction_ms',
         'selection_ms','IG_ms','FG_ms','OG_ms','grounding_ms','tool_call_ms','end_to_end_ms',
         'memory_count','llm_calls','input_tokens','cached_input_tokens','output_tokens',
         'stale_memory_reused','out_of_scope_memory_reused','billed_cost')


def log_case(path, *, case_id:str, mode:str, result:Mapping[str,Any],
             expected_tool:str|None, expected_args:Mapping[str,Any]|None,
             task_success:bool, model_usage:Mapping[str,Any]|None=None,
             stale_memory_reused:bool|None=None,out_of_scope_memory_reused:bool|None=None):
    """Gold labels come from your independent workload/fixture, not from gate decisions.

    None = unavailable, not zero. For clarification cases use expected_tool=None and
    expected_args=None; task_success should independently verify correct abstention.
    No query text, argument values or memory records are written to CSV.
    """
    grounded=result.get('grounded'); selected=result.get('selected_tool')
    exact=(None if expected_args is None else int(bool(grounded and grounded.ready and
        selected==expected_tool and text(grounded.arguments)==text(expected_args))))
    row={**result.get('metrics',{}),**(model_usage or {}),'case_id':case_id,'mode':mode,
         'status':result.get('status'),'tool_selection_correct':int(selected==expected_tool),
         'argument_exact_match':exact,'task_success':int(task_success),
         'stale_memory_reused':None if stale_memory_reused is None else int(stale_memory_reused),
         'out_of_scope_memory_reused':None if out_of_scope_memory_reused is None else int(out_of_scope_memory_reused)}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    new=not path.exists() or path.stat().st_size==0
    with path.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=COLUMNS,extrasaction='ignore')
        if new: w.writeheader()
        w.writerow(row)
