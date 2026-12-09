# TriGate-MCP

**Beyond Memory Retrieval: Tool-Conditioned Gated Memory for Efficient LLM Agents**

> Research prototype | Phase 1: modular gate implementation and local verification

TriGate-MCP is a tool-aware memory management framework for LLM agents using the Model Context Protocol (MCP). It investigates whether controlling memory admission, reconciliation and retrieval using user intent, tool descriptions, parameter schemas and contextual scope can improve tool execution accuracy and reduce unnecessary model–tool interactions.

The project is being developed as a reproducible research framework for a potential machine learning / AI conference submission. Performance improvements are research hypotheses, not established results.

## 1. Research motivation

Conventional agent memory often retrieves information based on semantic relevance to a query. Tool execution, however, requires more than relevance: a remembered value must apply to the current user, account, session or task, remain valid, and satisfy the target tool's parameter schema. Incorrect or stale values can cause invalid calls, unnecessary clarification or additional retrieval rounds.

TriGate-MCP separates the memory lifecycle into three gates. The framework aims to:

- Retain useful tool-conditioned memories instead of indiscriminately storing information.
- Reconcile corrections, expire obsolete records and prevent temporary requests from overwriting persistent preferences.
- Provide validated memory context to the LLM and ground missing tool arguments.
- Measure the resulting trade-off between task accuracy, token cost, latency and memory consistency.

The research scope is the three gates. Unified abstraction of similar tools is outside the current contribution and is left to future work.

## 2. Architecture

```mermaid
flowchart TD
    U[User query] --> X[Intent and candidate extraction]
    X --> IG[Input Gate]
    R[Tool registry and schemas] --> IG
    M[(Scoped memory store)] <--> IG
    IG -->|Validated reconciliation| FG[Forget Gate]
    M <--> FG
    R --> FG
    FG -->|Updated memory state| OG[Output Gate]
    M --> OG
    R --> OG
    OG -->|Read-only tool views and context| L[LLM tool selection]
    L --> B[Argument grounding and validation]
    OG --> B
    B -->|Authorized, complete call| C[MCP client]
    B -->|Missing or conflicting required fields| Q[Clarification]
    C <--> S[MCP servers]
    C --> A[Verified tool result and agent response]
```

The gates execute on the agent/orchestration side. MCP servers retain their canonical tool schemas and independently enforce authorization and eligibility. Tool descriptions enriched by the Output Gate are client-side views; they do not grant permissions or modify server schemas.

### 2.1 Input Gate (IG)

Decides which extracted candidate memories may be inserted, ignored or routed to reconciliation.

$$
G_I(x)=\sigma(\alpha_1R_I+\alpha_2R_P+\alpha_3N+\alpha_4C+b_I)
$$

- `R_I`: user intent relevance.
- `R_P`: intent-conditioned tool/parameter relevance.
- `N`: novelty relative to memory in the same scope.
- `C`: extraction confidence.

Tool relevance is independently weighted for each tool, rather than normalized across the registry:

$$
w_i(I_t)=\sigma((S(I_t,T_i)-\mu_T)/\tau),\qquad
R_P(x)=\max_{i,p\in\mathcal D_i}w_i(I_t)S(x,p).
$$

A hard validation predicate checks scope, write permission, trusted provenance, matching fields and schema compatibility before admission. Existing canonical key–scope pairs are routed to the Forget Gate, bypassing the novelty threshold but not validation. The Input Gate does not overwrite existing records.

### 2.2 Forget Gate (FG)

Reconciles existing memory, with actions `Replace`, `Refresh`, `Deactivate`, `Delete` and `Retain`.

$$
G_F(m,x,t)=\sigma(\beta_1D_C+\beta_2D_T+\beta_3D_S+\beta_4(1-U_F)+b_F)
$$

- `D_C`: conflict between normalized values with the same key and exact scope.
- `D_T`: temporal decay, $1-e^{-\lambda_k\Delta t}$.
- `D_S`: incompatibility with associated schemas; absence of an associated tool alone is not incompatibility.
- `U_F`: estimated future utility based on validated reuse frequency and recency.

Authenticated deletion takes precedence. Validated superseding evidence permits replacement or refresh. Expiry, revocation and unresolved material conflicts block reuse. Soft forgetting deactivates rather than permanently deletes a record. Temporary changes are kept within their own scopes.

### 2.3 Output Gate (OG)

Selects memories for read-only tool enrichment and parameter grounding.

$$
G_O(m,T_i,t)=\sigma(\gamma_1R_I^O+\gamma_2R_D^O+\gamma_3R_P^O+\gamma_4R_C^O+\gamma_5R_T^O+\gamma_6\rho+b_O)
$$

- `R_I^O`: intent relevance; `R_D^O`: tool description relevance.
- `R_P^O`: maximum relevance to the tool's parameter/contextual fields.
- `R_C^O`: contextual consistency; `R_T^O`: temporal freshness.
- `rho`: stored confidence.

Retrieval requires both a score above the configured threshold and hard validation. Parameter grounding separately evaluates the specific target field, not just the maximum score across all fields. The most specific applicable scope wins, subject to validity and conflict checks. Valid explicit user values take precedence; invalid explicit values must not silently fall back to memory.

Provider-defined contextual fields may support advisory eligibility annotations (`eligible`, `ineligible`, `unknown`). They are not sent as tool arguments. Three rendering conditions are planned: unchanged descriptions, rewritten descriptions, and unchanged descriptions plus a late structured context block.

### Shared mathematics and memory model

The gates use the sigmoid $\sigma(z)=1/(1+e^{-z})$ and normalized embedding cosine similarity:

$$
S(a,b)=\frac12\left(1+\frac{E(a)^\top E(b)}{\|E(a)\|_2\|E(b)\|_2}\right).
$$

A memory record is represented in the manuscript as $m=(k,v,c,t,\rho,s,a,e)$: canonical key, value, context, timestamp, confidence, provenance, active status and expiration. Reuse statistics and verification metadata support the implementation. Task scope takes precedence over session scope, which takes precedence over persistent scope. The current implementation uses configurable policies, not a learned policy or a production security boundary.

## 3. Repository structure

```text
trigate_mcp_impl/
├── core/
│   ├── __init__.py
│   ├── models.py              # Memory, scope, context, candidate, tool and policy
│   ├── config.py              # Gate weights, thresholds, decay and feature flags
│   ├── embeddings.py          # Similarity, embeddings and score helpers
│   └── orchestrator.py        # TriGateEngine: coordinates gates and grounding
├── gates/
│   ├── __init__.py            # Public exports of all three gate classes
│   ├── input_gate.py          # Admission and reconciliation routing
│   ├── forget_gate.py         # Reconciliation and forgetting decisions
│   └── output_gate.py         # Read-only retrieval and tool conditioning
├── memory/
│   ├── __init__.py
│   ├── memory_store.py        # Scoped records, revisions and reuse tracking
│   └── parameter_matcher.py   # Schema / field matching and trust helpers
├── baselines/                 # Planned alternative memory architectures
│   ├── __init__.py
│   ├── full_context.py        # Full interaction history
│   ├── rag.py                 # Conventional vector retrieval
│   ├── mem0_baseline.py       # Mem0 adapter
│   ├── sage_baseline.py       # SAGE comparison, subject to reproducibility
│   ├── amac_baseline.py       # A-MAC comparison, subject to reproducibility
│   └── slot_tracking.py       # Structured parameter memory
├── mcp_tools/                 # Planned mock MCP tool servers
│   ├── __init__.py
│   ├── travel_server.py
│   ├── payment_server.py
│   └── calendar_server.py
├── benchmarks/                # Planned workload and labels
│   ├── __init__.py
│   ├── dataset_generator.py
│   ├── development.jsonl      # Calibration data
│   ├── trigatebench.jsonl     # Held-out evaluation conversations
│   └── ground_truth.jsonl     # Independent gold labels
├── evaluation/                # Planned experiment and reporting pipeline
│   ├── __init__.py
│   ├── run_experiments.py
│   ├── metrics.py
│   ├── ablation.py
│   ├── statistical_tests.py
│   └── visualize.py
├── tests/                     # Planned split of gate-specific tests
│   ├── __init__.py
│   ├── test_input_gate.py
│   ├── test_forget_gate.py
│   └── test_output_gate.py
├── results/
│   ├── raw_results.jsonl      # Future execution traces (sanitized)
│   ├── summary.csv            # Future aggregated metrics
│   └── figures/
│       └── .gitkeep
├── trigate.py                 # Compatibility exports for the reference API
├── mcp_adapter.py             # Bridge to connected MCP client; host callbacks
├── experiment.py              # Existing A/B configuration and CSV logging
├── test_trigate.py            # Existing combined reference unit tests
├── test_results.txt           # Reference unit test output, not performance data
├── requirements.txt          # Core dependencies
├── requirements-neural.txt   # Optional neural embedding dependencies
├── .env.example               # Placeholder configuration; never commit secrets
├── .gitignore
└── README.md
```

**Implementation note:** The tree describes the intended repository. A file created during scaffolding may still be empty. The existing combined test suite remains the source of reference correctness tests until it is migrated into `tests/`. Do not count the combined and migrated copies as independent tests. The existing `experiment.py` provides configuration and logging helpers, not a complete benchmark runner.

## 4. Implementation phases

| Phase | Deliverable | Status |
| --- | --- | --- |
| 1 | Implement three gates, shared models, in-memory store, orchestrator and tests | In progress (Vedant) — reference package implemented; local integration verification |
| 2 | Build travel, mock payment and calendar MCP servers; integrate a shared LLM and extraction pipeline | Planned |
| 3 | Build TriGateBench pilot with 50 labeled multi-turn conversations | Planned |
| 4 | Implement RAG, Mem0 and structured parameter tracking baselines; add further published comparators when feasible | Planned |
| 5 | Calibrate weights, thresholds and decay rates on separate development data | Planned |
| 6 | Run 500 held-out conversations, public benchmark adaptations, ablations and scalability evaluations | Planned |
| 7 | Analyze statistics, generate figures, document reproducibility and update the paper | Planned |

### Phase 1 — Current tasks

- [x] Define mathematical formulations and decision rules in the research manuscript.
- [x] Prepare the modular Python reference implementation.
- [x] Export `InputGate`, `ForgetGate` and `OutputGate` through `gates/__init__.py`.
- [x] Run the combined reference test suite (22/22 passing in the supplied package).
- [ ] Run the full unit test suite in the local repository after copying all dependencies.
- [ ] Confirm all eight gate-flag combinations are supported and tested.
- [ ] Add any missing gate-specific and integration tests before starting Phase 2.

### Phase 2 — Server and LLM integration

Create three deterministic mock MCP environments with synthetic data and resettable state. Travel tests cover destination, dates and traveler counts; payment tests use simulated accounts and eligibility only; calendar tests cover dates, time zones and scope changes. Connect the same LLM backend and embedding model across experimental arms. Supply host callbacks for intent/candidate extraction, tool selection, authorization and result verification. Extend the single-tool adapter with an agent loop for multi-call tasks. Evaluate database-backed memory (e.g., PostgreSQL with pgvector) separately from the current in-memory prototype.

### Phase 3 — Pilot workload

Create 50 independently labeled multi-turn conversations across five scenario categories (initial target: 10 per category): relevant/irrelevant memory, corrections and contradictions, cross-session retention, overlapping task scopes, and dynamic tool eligibility/enrichment. Each case specifies the user inputs, session/task transitions, expected gate actions, valid argument values, expected clarification behavior and final provider state. Use separate development cases for tuning, and freeze the pilot evaluation cases before comparing methods.

### Phase 4 — Baselines

Start with conventional vector RAG, Mem0 and structured parameter tracking, compared with TriGate-MCP. Include full history, no memory, latest-value storage, and rules-only gates as additional controls. Evaluate schema-guided state tracking, A-MAC, SAGE, MemGPT/Letta and MemTool when compatible implementations and reproducible configurations are available. Distinguish direct implementations from adaptations; not all methods solve the same task.

### Phase 5 — Calibration

Tune weights, biases, thresholds, embedding choices and decay rates on development data only. Save the selected configuration, data split, code revision and model versions. Never tune against held-out results. The present reference weights are illustrative.

### Phase 6 — Main evaluation

Expand to 500 held-out conversations (target: 100 per scenario category). Include travel, simulated banking, retail, calendar and healthcare scheduling only where corresponding mock tools are implemented. Adapt public benchmarks where their tasks map to the research questions. Use multiple LLM backbones, repeated trials, held-out tool schemas and independent initial states. Vary registry size and memory size independently. Compare cold/warm cache conditions for the three tool rendering strategies.

### Phase 7 — Analysis and reporting

Aggregate results by architecture, scenario, gate and LLM. Report paired confidence intervals, variability, failure cases, latency percentiles and the accuracy–cost trade-off. Publish only measurements from executed experiments. Document the exact environment, configurations and benchmark versions.

## 5. Research questions and metrics

| ID | Research question | Principal measures |
| --- | --- | --- |
| RQ1 | Does IG improve tool-relevant memory admission? | Precision, recall, F1, tool parameter coverage, write latency |
| RQ2 | Does FG reduce contradictions and stale arguments without harmful forgetting? | Reconciliation action accuracy/macro-F1, contradiction resolution, stale reuse, false overwrite/deactivation |
| RQ3 | Does OG reduce LLM-mediated retrieval and improve grounding? | Parameter resolution, argument exact match, tool selection, clarification and retrieval rounds |
| RQ4 | Does the complete system improve efficiency without sacrificing accuracy? | Verified task success, end-to-end latency, tokens, billed cost, model and tool calls |
| RQ5 | How does the system scale? | P50/P95/P99 latency, throughput, memory footprint, accuracy at different registry/memory sizes |
| RQ6 | What does each gate and scoring feature contribute? | Gate-level and feature-level ablation results |

Count actual database queries, embedding calls, LLM-mediated retrieval calls, model invocations, individual MCP calls and model–tool rounds separately. Include all gate and extraction overheads in latency and cost. Treat unavailable measurements as missing, not zero.

## 6. Evaluation design

### Pilot comparison

| Architecture | Description |
| --- | --- |
| RAG | Semantic retrieval over memory records |
| Mem0 | Persistent memory baseline |
| Structured tracking | Schema-aware slots and deterministic argument binding |
| TriGate-MCP | All three gates with weighted scoring |

50 pilot conversations × 4 architectures = **200 conversation executions per LLM per trial**, excluding development, additional controls and repeated runs.

### Gate ablations

| Configuration | IG | FG | OG | Reference mode |
| --- | --- | --- | --- | --- |
| Conventional memory | Off | Off | Off | `ungated` |
| IG only | On | Off | Off | To add / test |
| FG only | Off | On | Off | To add / test |
| OG only | Off | Off | On | To add / test |
| Without IG | Off | On | On | `without_IG` |
| Without FG | On | Off | On | `without_FG` |
| Without OG | On | On | Off | `without_OG` |
| Full TriGate-MCP | On | On | On | `gated` |

Additional reference modes: `rules_only` isolates weighted scores from deterministic gate logic; `no_memory` provides a no-memory control. The existing ungated engine uses conventional memory operations inside the same harness; it is not a complete independent RAG or ordinary LLM agent baseline. Implement those separately.

For all fair comparisons, keep the LLM, tools, dataset, initial memory, execution budgets, model settings and mandatory security checks comparable. Replace removed gates with conventional memory operations. Do not disable access control or final tool schema validation in an executable baseline. Test weaker scope behavior only in isolated, synthetic policy experiments.

### Example workload

| Turn | User message | Expected outcome |
| --- | --- | --- |
| 1 | I want to travel to Paris with five travelers. I watched a movie yesterday. | Retain applicable destination and traveler count if admitted; ignore irrelevant movie information. |
| 2 | Actually, make it three travelers. | Reconcile 5 → 3 within the same task scope. |
| 3 | Find flights for my trip. | Ground Paris and 3; ask for the missing travel date rather than inventing it. |

Labels are assigned before evaluation, independently of gate predictions. For stateful tasks, evaluate the actual mock server's final state rather than relying solely on an LLM judge.

### Public benchmark candidates

- [LongMemEval](https://github.com/xiaowu0162/LongMemEval): long-term memory and knowledge updates.
- [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue): intent and parameter/state tracking.
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html): tool selection and argument accuracy.
- [ToolSandbox](https://machinelearning.apple.com/research/toolsandbox-stateful-conversational-llm-benchmark): stateful tool interaction.
- [tau2-bench](https://github.com/sierra-research/tau2-bench): stateful agent task completion.
- Mem2ActBench: additional candidate identified in the manuscript for memory-conditioned tool use; verify release/access before integration.

These are proposed evaluation sources, not completed integrations. Document adaptations and do not claim official leaderboard scores unless the official protocol is followed.

## 7. Local setup (Windows PowerShell)

Run commands from the repository root, with the Phase 1 implementation files populated.

```powershell
# Create a virtual environment if one does not already exist
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For neural embeddings (the first model load may require a download):

```powershell
python -m pip install -r requirements-neural.txt
```

Check imports and run the existing tests:

```powershell
python -c "from gates import InputGate, ForgetGate, OutputGate; print('All gates imported successfully')"
python -c "import core.orchestrator; print('Orchestrator imported successfully')"
python -m unittest -v test_trigate
```

To save local unit test output:

```powershell
python -m unittest -v test_trigate 2>&1 | Tee-Object -FilePath test_results.txt
```

The supplied reference package passes 22 tests. Your local results depend on the files you copied and the installed dependencies. The FastMCP servers, LLM callbacks and benchmark runner must be implemented before real end-to-end experiments can run.

## 8. Experimental outputs and reproducibility

The planned `results/` directory will contain sanitized raw execution logs, summarized metrics and figures. Include run ID, case ID, architecture, seed, model version, dataset version, configuration, timings, gate decisions and verified outcome. Record cache usage and cost from actual provider telemetry where available. Store no private account details, credentials or real customer records.

Planned figures include admission precision/recall/F1, conflict resolution, token breakdown, P95 latency against tool count, gate ablations and the accuracy–token trade-off. Use paired bootstrap confidence intervals at the conversation level where appropriate; account for repeated trials and report failures, including correct abstention and unnecessary clarification.

## 9. Current limitations

- Real LLM/MCP performance experiments have not been completed.
- The reference store is in memory; database-level permissions, uniqueness and transaction guarantees require a separate implementation and evaluation.
- Contextual consistency and extraction/authority verification depend on the host application; they are not fully learned components.
- The current scoring parameters are illustrative and require calibration.
- A strong deterministic schema-guided baseline may perform as well as the proposed scoring gates. This is an empirical question.
- Model-dependent cache behavior and embedding overhead can offset any reduction in retrieval or tool rounds.

Use only synthetic data and mock side effects for the experimental environment. Keep the repository private until publication and any applicable employer/IP requirements have been reviewed.
$root = git rev-parse --show-toplevel
$prefix = git rev-parse --show-prefix

@"

## Phase 1 - Final Experimental Results

Phase 1 is complete: 130 configurations and 4,890 scored checkpoints.

| Metric | TriGate-R | Mem0 |
|---|---:|---:|
| Strict task success | 81.35% | 67.48% |
| Cross-tool success | 87.50% | 50.00% |
| Correction accuracy | 98.56% | 44.60% |
| Reader memory context | 133.09 B | 642.07 B |
| Processing cycle | 10.89 s | 10.17 s |

TriGate-R achieves 13.87 percentage points higher task success
and 79.27% smaller reader memory context than the tested Mem0 baseline.

[Complete Phase 1 results and analysis](${prefix}results/phase1/analysis_final/README.md)

Results represent synthetic development evaluation.
Real-time MCP integration and independent validation remain pending.

"@ | Add-Content "$root\README.md" -Encoding utf8
---

**Next milestone:** complete local Phase 1 tests, then implement the three mock FastMCP servers and shared LLM integration. The objective is a fair, reproducible comparison of memory mechanisms—not a predetermined performance improvement.
