# TriGate-MCP | Phase 1 V2 results

**Development evidence only. Full all-suite data imported.**

1 unique completed V2 runs; 4890 method-checkpoints. No V1 or original pilot data included. No pooling across runs.

## Run inventory
| Run | Suite | Threshold | Configurations/arm | Checkpoints/arm | Observed tool counts |
| --- | --- | --- | --- | --- | --- |
| final_060 | all | 0.6 | 130 | 815 | 1,5,10,20 |

## Strict task success
| Run | TriGate-W-Key | TriGate-R | TriGate-W | Mem0 | Full-history | No-memory |
| --- | --- | --- | --- | --- | --- | --- |
| final_060 | 81.0% | 81.3% | 57.1% | 67.5% | 92.4% | 0.0% |

### final_060
| Method | Strict success (n/N) | Param. recall | Param. F1 | Context (B) | Reader tokens | Cycle (s) |
| --- | --- | --- | --- | --- | --- | --- |
| TriGate-W-Key | 660/815 | 81.5% | 0.815 | 133.1 | 743.9 | 11.25 |
| TriGate-R | 663/815 | 81.8% | 0.818 | 133.1 | 743.9 | 10.89 |
| TriGate-W | 465/815 | 68.2% | 0.701 | 123.3 | 739.6 | 11.18 |
| Mem0 | 550/815 | 72.2% | 0.723 | 642.1 | 853.5 | 10.17 |
| Full-history | 753/815 | 93.9% | 0.940 | 1373.5 | 1001.3 | 1.29 |
| No-memory | 0/815 | 0.0% | 0.000 | 2.0 | 700.1 | 1.10 |

## Joint-success context reductions
| Run | Baseline | Joint n | W-Key (B) | Baseline (B) | Reduction |
| --- | --- | --- | --- | --- | --- |
| final_060 | Mem0 | 515 | 138.38 | 544.78 | 74.60% |
| final_060 | Full-history | 622 | 143.18 | 1206.59 | 88.13% |
| final_060 | TriGate-R | 654 | 148.72 | 148.72 | 0.00% |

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

![04_reader_memory_context](figures/04_reader_memory_context.png)

![05_serialized_memory_growth](figures/05_serialized_memory_growth.png)

![06_conversation_length](figures/06_conversation_length.png)

![07_tool_count](figures/07_tool_count.png)

![08_error_rates](figures/08_error_rates.png)

![09_processing_latency](figures/09_processing_latency.png)

![10_input_tokens](figures/10_input_tokens.png)

![11_embedding_cache](figures/11_embedding_cache.png)

![12_accuracy_context_tradeoff](figures/12_accuracy_context_tradeoff.png)

![13_scenario_performance](figures/13_scenario_performance.png)

![14_joint_success_context](figures/14_joint_success_context.png)

![15_cross_tool_success](figures/15_cross_tool_success.png)

![16_query_latency_tools](figures/16_query_latency_tools.png)

![17_cycle_latency_tools](figures/17_cycle_latency_tools.png)
