# Claim and evidence map — pending financial experiments

| Claim | Evidence | Current limit |
| --- | --- | --- |
| Base fitting and POT do not use target labels | caches exclude y; runtime guards; full-cohort gate tests; source audit | boundary training and validation are explicitly supervised |
| Model/threshold selection precedes test target access | six-fit/21-record synthetic gate plus checkpoint replay; actual runs must save test_label_gate.json | not a security sandbox; historical test partitions were previously inspected |
| Implementation runs with complete data | CQ j-1212-4bdade:70 passed in30.18s; fixed source732df102d67ebac7289aa28001825efc98b80801;12 file fingerprints verified locally | GPU real-shape qualification still pending |
| Hidden-state correction improves anomaly detection | must use all four full three-seed before/after results, confidence intervals and Holm-adjusted group tests | no claim yet; mean F1 gain alone is insufficient |
| Hidden states add information beyond label supervision | compare compact/full-hidden probes to same-label score-only and threshold controls | no claim yet; multiple controls are exploratory |
| Pretraining contributes specific value | matched random-backbone compact correction and before/after | no claim yet; one architecture does not establish model-family generality |
| Boundary is compact | validation-selected k vs full-probe balanced-accuracy tolerance; score-only comparator | predictive coordinates conditional on score context; prior8D bottleneck already limits input |
| Selected dimensions are causal knowledge knobs | no activation intervention in this protocol | unsupported; must not claim causal mechanism |
| Results generalize to financial deployment | would require new independent, prospective and preferably real transactions | unsupported by retrospective grouped SD data and synthetic TabFormer |

Publish all negative/insignificant outcomes. Do not substitute the historical Kronos-vs-IsolationForest gains for the new KB before/after experiment.
