# Phase 1: mathematical correctness and gate ablations

Branch: `phase-one-testing`.

This is a correctness test suite for the modular TriGate-MCP reference implementation, not TriGateBench or an LLM benchmark. It uses fixed timestamps, synthetic data, controlled similarities, and deterministic embedding test doubles. No paid API, MCP server, real user information, or GPU is required. Passing means that the specified assertions passed, not that all conceivable cases are correct or that TriGate-MCP outperforms another architecture.

## Changed files

- `experiment.py`: all eight named gate configurations; preserves `config_for`, `make_engine`, and CSV logging API. `rules_only` and `no_memory` remain additional modes, outside the factorial matrix.
- `test_trigate.py`: the original combined 22-test reference suite, retained unchanged.
- `tests/phase1_fixtures.py`: reusable synthetic inputs and restrictive demonstration policy.
- `tests/test_input_gate.py`: normalized cosine, sigmoid, numerical IG features, threshold behavior, schema/scope/provenance checks, empty and expanded registries.
- `tests/test_forget_gate.py`: temporal half-life, windowed reuse utility, schema compatibility, exact-scope conflicts, expiry/deletion precedence.
- `tests/test_output_gate.py`: numerical OG and parameter-specific scores, scope precedence, conflict abstention, three-valued eligibility, canonical schema preservation.
- `tests/test_gate_combinations.py`: named mode configuration and observable behavior of each combination, independent stores, invalid explicit arguments, account isolation, untrusted-source policy, expiry and deletion.
- `evaluation/run_phase1_tests.py`: full-suite runner and CSV/text/JSON reporting with nonzero exit status on incomplete or failed tests.

The patch does not modify the actual gate equations, default weights, baseline behavior, or core storage implementation. It assumes `trigate.py` exports the modular public API and `mcp_adapter.py`, `core/`, `memory/`, and `gates/` contain the supplied Phase 1 reference implementation. Review changes to any matching files before overwriting them.

## Mathematical mapping

| Formula / behavior | Implementation | Test coverage |
|---|---|---|
| Normalized cosine and sigmoid | `core/embeddings.py` | Known vector angles, saturation |
| IG: sigmoid(alpha · [RI, RP, N, C] + bias) | `gates/input_gate.py` | Hand-calculated feature values, thresholds, validation and reconciliation |
| IG independent tool weight and maximum field relevance | `InputGate.decide` | Low-relevance decoy does not dilute maximum |
| FG: sigmoid(beta · [DC, DT, DS, 1−UF] + bias) | `gates/forget_gate.py`, `core/config.py` | Hand calculation, reuse window, half-life, scope, schema changes |
| FG ordered actions | `ForgetGate.decide`, `TriGateEngine.process` | Replace/refresh, retain, deactivate, authorized delete |
| OG: sigmoid(gamma · [RI, RD, RP, RC, RT, rho] + bias) | `gates/output_gate.py` | Distinct tool and parameter scores, threshold rejection |
| OG scope/eligibility/argument precedence | `OutputGate.resolve`, `TriGateEngine.ground` | Conflicts, task/session/persistent priority, explicit arguments, invalid values |

## Eight experimental modes

| Mode | IG | FG | OG |
|---|---:|---:|---:|
| ungated | 0 | 0 | 0 |
| IG_only | 1 | 0 | 0 |
| FG_only | 0 | 1 | 0 |
| OG_only | 0 | 0 | 1 |
| without_OG | 1 | 1 | 0 |
| without_FG | 1 | 0 | 1 |
| without_IG | 0 | 1 | 1 |
| gated | 1 | 1 | 1 |

Disabled IG uses a conventional store-all admission policy subject to host write/scope/freshness checks. Disabled FG uses latest-value updates with hard lifecycle checks. Disabled OG uses conventional schema-compatible scoped grounding, chooses the newest value at the highest applicable scope, and does not add the eligibility annotation. It still supports argument hints in its current rendering implementation. Thus these are ablations of the existing engine, not independent external research baselines. The ungated baseline can overwrite an ambiguous value by design. All tested configurations retain final tool schema checks and host authorization policy; these tests are not a security certification. The full framework assumes validated extraction and policy callbacks. In particular, when IG is disabled, its tool-conditioned field validation is bypassed; final argument validation is still required. Test realistic ambiguous or unauthorized tool contexts and define the exact ablation protocol before using these arms for publication.

## Run locally (PowerShell)

```powershell
python -m pip install "jsonschema>=4.22,<5"
python -c "from trigate import TriGateEngine; from gates import InputGate, ForgetGate, OutputGate; print('Imports OK')"
python -m unittest -v test_trigate
python -m unittest discover -v
python -m evaluation.run_phase1_tests
```

Expected counts for this exact reference and patch: 22 original tests and 33 additional tests, 55 total; eight named modes pass. Counts may increase if local tests were added. A missing/empty suite or missing named mode is treated as incomplete. Use the local output, not the reference output, as evidence for your Git branch.

## Reports

Generated afresh under `results/phase1/`:

- `test_results.txt`: detailed unittest output and phase suite status.
- `unit_tests.csv`: each test ID, observed status and elapsed seconds.
- `gate_modes.csv`: all eight combinations and observed behavioral test status.
- `summary.csv`: counts, modes passed, completion status.
- `metadata.json`: timestamps, Python and dependency versions, Git commit/branch and dirty-state flag (if available).

These reports are not the synthetic benchmark's `summary.csv`; they are correctness artifacts only. Unit-test duration is not an estimate of LLM or MCP latency. Commit the code and then rerun from a clean checkout to associate output with a reproducible commit. Inspect report paths and outputs for any sensitive data before pushing.

## Completion criteria

1. Review the equations in the current manuscript and map to code as above.
2. The modular files import successfully from the local project root.
3. The combined reference suite and all discovered tests pass, without skips or unexpected successes.
4. All eight named gate combinations pass their behavioral tests, not just their configuration assertions.
5. Save and review the locally generated results, and commit the test code and appropriate reports on the dedicated branch.

The reference implementation uses in-memory storage, binary contextual consistency and illustrative gate parameters. Production persistence, database-enforced permissions, LLM extraction, live MCP integration, external baselines, calibration, and end-to-end benchmarks remain later phases. Do not infer a performance improvement or mathematical proof of all invariants solely from these tests.
