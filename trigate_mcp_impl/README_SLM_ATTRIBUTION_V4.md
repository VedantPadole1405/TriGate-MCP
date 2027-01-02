# TriGate-SLM Phase 2 development attribution repair v4

Applies to the reconstructed Phase 2 backend v3. Replaces only `evaluation/phase2/slm_extractor.py` and adds `test_slm_attribution_v4.py`. Back up the original extractor before extraction. No changes to the Windows download patch, model weights, hypotheses, original IG/FG/OG implementations, router, reader or baseline outputs.

The live smoke showed high independent entailment scores for competing ownership hypotheses and false positive update/negation scores. The original absolute-threshold rule rejected all three clauses. This development repair rejects explicit third-party/hypothetical cues; requires self support >=0.50; rejects competing ownership/hypothetical NLI scores exceeding self support by >=0.15; requires stronger relative self support for unanchored statements; and requires explicit correction/negation cues before allowing those operations. Retraction still needs literal-value support and gate authorization. These are heuristic development settings, not calibrated probabilities or a proven robust NLI solution. Hypothesis wording and model class layout remain unchanged. Do not claim equivalence to original Phase 3 v3. 

From the existing project root in PowerShell:

```powershell
Copy-Item .\evaluation\phase2\slm_extractor.py .\evaluation\phase2\slm_extractor.pre_v4.bak
$zip = "$env:USERPROFILE\Downloads\TriGate_SLM_Attribution_Repair_v4.zip"
python -m zipfile -l "$zip"
python -m zipfile -e "$zip" .
python -m unittest evaluation.phase2.test_slm_phase2 evaluation.phase2.test_slm_backend evaluation.phase2.test_slm_attribution_v4 -v
python -u -m evaluation.phase2.slm_smoke --execute --output results/slm_encoder_smoke_v4.json
```

32 offline tests passed in recovered code environment, including the exact observed NLI score replay with mock NER and embeddings. Actual encoder smoke remains unverified. A pass on the three inspected development messages does not establish generalization. Freeze the policy after independent development checks, use a disjoint evaluation set for research claims, and avoid tuning on held-out Mem2ActBench cases. Keep earlier results. If live checks fail, inspect the new attribution audit and downstream proposals/gates rather than blindly reducing thresholds. No API calls required for the smoke.
