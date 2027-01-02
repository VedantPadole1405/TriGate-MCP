# TriGate-SLM Phase 2 v6 consolidated backend repair

This cumulative backend-only package merges the existing v3 backend, v4 attribution repair, v5 performance patch and v6 recall patch, taking the newest version of each file. It fixes mixed-version installations such as a v6 slm_backend importing a missing v5 progress function. No architecture changes relative to the intended v6 code.

Extract at the existing trigate_mcp_impl root. Back up the current SLM modules first. The previous v2 integration files (slm_adapter.py, run_slm_phase2.py, compare_slm_phase2.py, test_slm_phase2.py) must already be installed. This package deliberately does NOT include or overwrite them, your patched replay runner selector, original core/gates/memory files, requirements, or results. No dependency changes. The bundled v5 encoder preserves single-worker Hugging Face downloads, FP16 environment options and shared static caches.

Run all five test modules:
python -m unittest evaluation.phase2.test_slm_phase2 evaluation.phase2.test_slm_backend evaluation.phase2.test_slm_attribution_v4 evaluation.phase2.test_slm_performance_v5 evaluation.phase2.test_slm_recall_v6 -v

Then run the live encoder smoke test and a separate 20-case development pilot. Keep previous v5 results. Test success with deterministic fixtures is not proof of real encoder accuracy. See original v6 recall README for research limitations.
