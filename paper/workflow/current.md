# Validated: publish four-dataset code and evidence to main

Executor: Codex directly; route kb-corrector-20261212-v1; venue none. [Task prompt](prompts/001-implement-qualify.md). No external-model call/delegation.

All four datasets completed;84 full-test records and24 checkpoint replays independently passed both CQ and local checks. The final storage version passed52 local algorithm/evidence checks,72 CQ full-data checks and GitHub Actions. Market numerical source732df102d67ebac7289aa28001825efc98b80801; TabFormer storage-only source237670bf0a567156581c999caa6332dac0423a7f. Its448545320-byte evidence package was recovered after the old500MiB collection failure. No paid compute; no active project jobs remain.

Mean F1 rises on all four;3 AP values decline. Only sd_crypto meets the prespecified primary F1 interval+Holm criterion. Sapienza/TabFormer are beaten by threshold-only controls; no universal, zero-label, pretraining-specific or causal-knob improvement is claimed. See docs/knowledge_boundary_results_CN.md and results/knowledge_boundary_20261212. All scientific work is complete; main-branch publication/remote verification remains.
