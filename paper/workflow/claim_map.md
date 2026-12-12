# Final claim and evidence map

| Claim | Evidence | Finding and limit |
| --- | --- | --- |
| Base fitting/POT are label-blind; boundary is supervised | code/cache guards; CQ72 tests; runtime flags | supported as implementation behavior; enhanced system is not zero-label |
| Full historical tests evaluated with recipes sealed first |84 run records; four gate hashes; four CQ/local verification reports |3939443 distinct test rows across tasks,3 seeds; prior historical test reuse remains |
| Mean F1 increases on all four tasks | results/knowledge_boundary_20261212/before_after.csv | supported descriptively; not uniformly statistically robust |
| Robust primary F1 increase | bootstrap95% interval + Holm4 adjusted group-swap p | only sd_crypto meets the predeclared conjunction; its AP decreases |
| Overall ranking improves across tasks | AP before/after | unsupported: Sapienza, crypto and TabFormer AP decrease; stock AP increases |
| Hidden boundary consistently beats extra-supervision controls | all84 records; paired_comparisons.json | unsupported: threshold-only wins on Sapienza and TabFormer; secondary controls exploratory |
| Stock result is ready for deployment | six test sequences, one validation sequence, original publisher preprocessing | unsupported: Holm p0.125 and unknown real-case independence |
| Small selected k proves unique hidden knowledge | probe_diagnostics.json | unsupported: score-only meets full-probe tolerance on all Sapienza/TabFormer seeds; original8D bottleneck |
| Pretraining confers a universal benefit | matched random-backbone controls | unsupported; one architecture is not a model-family generalization test |
| Coordinates are causal knobs | no intervention in this protocol | unsupported; only predictive coordinate selection |
| Evidence and code are reproducible | two pinned numerical/storage source commits; hashes; CQ/local audits; tests; usage/protocol docs |24 distinct published base fits; failed qualification/collection attempts disclosed separately; no paid compute |

Final results: docs/knowledge_boundary_results_CN.md. Full row evidence remains in private CQ downloads. No test-driven change was made to the numerical recipe after observing market results.
