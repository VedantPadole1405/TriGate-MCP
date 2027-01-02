# Resume the interrupted TriGate-EK held-out evaluation

Additive recovery utility for the duration-evidence Phase 2 runner. Extract this ZIP into `trigate_mcp_impl`. It adds `evaluation/phase2/resume_phase2.py` and `evaluation/phase2/test_resume_phase2.py`; it does not replace any existing source file or change any gate, threshold, tool shortlist, arm or split.

## PowerShell

From the original project root, confirm no original or resume runner is running. Do not run them concurrently. Close Excel if it has a summary CSV open.

```powershell
cd "$env:USERPROFILE\OneDrive\Desktop\Trigate\trigate_mcp_impl"
$run = "$env:LOCALAPPDATA\TriGate\results\phase2_ek_final_duration\heldout\20261211T110204Z_0fee9287"
python -m unittest evaluation.phase2.test_resume_phase2 -v
python -m evaluation.phase2.resume_phase2 --run $run
```

Expected, if the checkpoint is still at the reported count: 113 completed, 0 failed, 2,288 remaining of 2,401. The dry run reads the original manifest, verifies recorded code hashes and package/Python versions, reloads the original dataset/split, checks complete query records and route availability, and reports the plan. No output writes or explicit API/service calls are made by the dry run. If the dry run reports a mismatch, stop; do not bypass the check or recreate the split. Restore the original code/configuration or inspect the discrepancy.

Restore your OpenAI API key and service environment variables in the same terminal. Docker containers and credentials must be the same as in the original run. No dependency upgrades. The resume code cannot verify every native service's internal configuration or guarantee identical future model outputs. Check Neo4j authentication and MemOS service connectivity before executing.

```powershell
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $env:LOCALAPPDATA "TriGate\logs\ek_duration_resume_$stamp.log"
python -u -m evaluation.phase2.resume_phase2 --run $run --execute 2>&1 |
    Tee-Object -FilePath $log
```

## Recovery semantics

- The original `run_phase2.run_case` and `summarize` functions are reused. Original settings and ordered case IDs come from the existing manifest, not new CLI choices. No completed case-arm is re-executed. Recorded failures remain failures and are not retried automatically.
- The utility appends to the same run directory. Existing raw logs, manifest, and CSV exports are copied to a timestamped `resume_backups` subdirectory before any changes. Uncommitted write/query/audit/wall records are archived there and excluded from active logs, so aborted work is not counted as a completed result. The interrupted arm is rebuilt in a new isolated memory namespace from the beginning of that case.
- Complete saved routing traces are reused; only cases with no committed attempts may regenerate an incomplete trace. A missing or corrupt committed route or inconsistent completed query log blocks recovery. A malformed unterminated last JSONL line may be removed from active logs after backup. Mid-file corruption or duplicate terminal records blocks automatic recovery.
- Subsequent resumes use the same command. If a hard shutdown leaves `resume.lock`, first confirm **both** `run_phase2` and `resume_phase2` processes are stopped, then remove only the stale lock file. Original runner does not honor the resume lock, so do not start it alongside the resume utility.
- Registry index construction may occur again after restart. Archived partial work and repeated index construction can incur extra cost; report recovery overhead separately. Recorded per-query timing follows the original runner's attributed routing convention. A resumed experiment is not a deterministic reproduction of future LLM responses.
- The source hashes recorded in the original manifest are checked, including runner, EK engine, adapter, semantic keys and split code. Unrecorded files and external service deployments cannot be completely verified by the manifest. Record the interruption/resumption in the paper's reproducibility notes.

## Validation

11 offline checkpoint tests passed, including a mocked continuation that skips a committed arm and reuses its saved route. The actual Windows held-out checkpoint and real Docker/API services were not available for live validation here. Dry-run confirmation is mandatory before execution.
