# TriGate-MCP | Phase 1 V2 results

**Development evidence only. Full all-suite results not yet available; smoke/stress figures only.**

4 unique completed V2 runs; 312 method-checkpoints. No V1 or original pilot data included. No pooling across runs.

## Run inventory
| Run | Suite | Threshold | Configurations/arm | Checkpoints/arm | Observed tool counts |
| --- | --- | --- | --- | --- | --- |
| smoke_050 | smoke | 0.5 | 5 | 12 | 1,5 |
| smoke_060 | smoke | 0.6 | 5 | 12 | 1,5 |
| smoke_070 | smoke | 0.7 | 5 | 12 | 1,5 |
| stress_060 | stress | 0.6 | 8 | 16 | 1 |

## Strict task success
| Run | TriGate-W-Key | TriGate-R | TriGate-W | Mem0 | Full-history | No-memory |
| --- | --- | --- | --- | --- | --- | --- |
| smoke_050 | 100.0% | 100.0% | 100.0% | 66.7% | 91.7% | 0.0% |
| smoke_060 | 100.0% | 100.0% | 50.0% | 83.3% | 100.0% | 0.0% |
| smoke_070 | 100.0% | 100.0% | 0.0% | 83.3% | 100.0% | 0.0% |
| stress_060 | 93.8% | 93.8% | 68.8% | 100.0% | 100.0% | 0.0% |

### smoke_050
| Method | Strict success (n/N) | Param. recall | Param. F1 | Context (B) | Reader tokens | Cycle (s) |
| --- | --- | --- | --- | --- | --- | --- |
| TriGate-W-Key | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 8.30 |
| TriGate-R | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 7.92 |
| TriGate-W | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 8.35 |
| Mem0 | 8/12 | 72.7% | 0.727 | 442.6 | 771.0 | 8.62 |
| Full-history | 11/12 | 90.9% | 0.909 | 309.1 | 736.0 | 1.29 |
| No-memory | 0/12 | 0.0% | 0.000 | 2.0 | 666.8 | 1.13 |

### smoke_060
| Method | Strict success (n/N) | Param. recall | Param. F1 | Context (B) | Reader tokens | Cycle (s) |
| --- | --- | --- | --- | --- | --- | --- |
| TriGate-W-Key | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 8.58 |
| TriGate-R | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 8.22 |
| TriGate-W | 6/12 | 69.7% | 0.745 | 176.8 | 724.9 | 8.42 |
| Mem0 | 10/12 | 81.8% | 0.818 | 430.9 | 768.3 | 9.11 |
| Full-history | 12/12 | 100.0% | 1.000 | 309.1 | 736.0 | 1.44 |
| No-memory | 0/12 | 0.0% | 0.000 | 2.0 | 666.8 | 1.14 |

### smoke_070
| Method | Strict success (n/N) | Param. recall | Param. F1 | Context (B) | Reader tokens | Cycle (s) |
| --- | --- | --- | --- | --- | --- | --- |
| TriGate-W-Key | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 8.27 |
| TriGate-R | 12/12 | 100.0% | 1.000 | 199.2 | 733.9 | 8.35 |
| TriGate-W | 0/12 | 21.2% | 0.282 | 105.7 | 700.0 | 8.14 |
| Mem0 | 10/12 | 81.8% | 0.818 | 423.8 | 766.7 | 8.72 |
| Full-history | 12/12 | 100.0% | 1.000 | 309.1 | 736.0 | 1.32 |
| No-memory | 0/12 | 0.0% | 0.000 | 2.0 | 666.8 | 1.05 |

### stress_060
| Method | Strict success (n/N) | Param. recall | Param. F1 | Context (B) | Reader tokens | Cycle (s) |
| --- | --- | --- | --- | --- | --- | --- |
| TriGate-W-Key | 15/16 | 93.8% | 0.938 | 92.9 | 463.2 | 9.61 |
| TriGate-R | 15/16 | 93.8% | 0.938 | 92.9 | 463.2 | 9.11 |
| TriGate-W | 11/16 | 81.2% | 0.850 | 86.4 | 460.4 | 9.45 |
| Mem0 | 16/16 | 100.0% | 1.000 | 320.6 | 514.3 | 6.13 |
| Full-history | 16/16 | 100.0% | 1.000 | 178.3 | 473.6 | 1.22 |
| No-memory | 0/16 | 0.0% | 0.000 | 2.0 | 433.5 | 1.03 |

## Joint-success context reductions
| Run | Baseline | Joint n | W-Key (B) | Baseline (B) | Reduction |
| --- | --- | --- | --- | --- | --- |
| smoke_050 | Mem0 | 8 | 175.62 | 413.00 | 57.48% |
| smoke_050 | Full-history | 11 | 186.45 | 301.82 | 38.22% |
| smoke_050 | TriGate-R | 12 | 199.17 | 199.17 | 0.00% |
| smoke_060 | Mem0 | 10 | 182.00 | 411.30 | 55.75% |
| smoke_060 | Full-history | 12 | 199.17 | 309.08 | 35.56% |
| smoke_060 | TriGate-R | 12 | 199.17 | 199.17 | 0.00% |
| smoke_070 | Mem0 | 10 | 182.00 | 404.30 | 54.98% |
| smoke_070 | Full-history | 12 | 199.17 | 309.08 | 35.56% |
| smoke_070 | TriGate-R | 12 | 199.17 | 199.17 | 0.00% |
| stress_060 | Mem0 | 15 | 98.93 | 320.20 | 69.10% |
| stress_060 | Full-history | 15 | 98.93 | 176.53 | 43.96% |
| stress_060 | TriGate-R | 15 | 98.93 | 98.93 | 0.00% |

## Interpretation and limitations

- All runs are author-generated development diagnostics, host-supplied scopes, and schema-valid mock calls. No verified provider state, real MCP execution, or held-out claims.
- Strict success requires exact calls or strict clarification. Parameter recall is the runner's parameter accuracy; errors have metric-specific denominators and can overlap.
- Smoke thresholds share cases; use trace hashes to verify replay. Live reader/embedding variability remains; changes in Mem0 or Full-history across thresholds cannot be attributed to IG.
- Reader context, record payload, estimated cache bytes and native disk use are different quantities. Mem0 internal LLM tokens/calls are unmeasured. No total-memory or total-cost superiority claim.
- Weighted gating must be compared to TriGate-R; a tie does not establish incremental benefit. Do not tune on a future held-out benchmark.
- Each scenario is reported separately; the all suite repeats some conversations across registry configurations. Do not treat all query rows as independent. Query-micro and conversation-macro means are in CSV.
- Missing scalability curves are deliberately omitted when the data do not include a relevant sweep.

## Figures

![01_task_success](figures/01_task_success.png)

![02_parameter_metrics](figures/02_parameter_metrics.png)

![03_threshold_sensitivity](figures/03_threshold_sensitivity.png)

![04_reader_memory_context](figures/04_reader_memory_context.png)

![05_serialized_memory_growth](figures/05_serialized_memory_growth.png)

![07_tool_count](figures/07_tool_count.png)

![08_error_rates](figures/08_error_rates.png)

![09_processing_latency](figures/09_processing_latency.png)

![10_input_tokens](figures/10_input_tokens.png)

![11_embedding_cache](figures/11_embedding_cache.png)

![12_accuracy_context_tradeoff](figures/12_accuracy_context_tradeoff.png)

![13_scenario_performance](figures/13_scenario_performance.png)

![14_joint_success_context](figures/14_joint_success_context.png)
