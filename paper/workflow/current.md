# Completed: KronosAD knowledge-boundary paired experiments

Executor: Codex directly; route kb-corrector-20261212-v1; venue none. [Executed task prompt](prompts/001-implement-qualify.md). No external-model call or delegation.

Published to GitHub main: result commit3e5543098ed02438bae4c94f6d83fb62bff7b7c0; [Chinese report](https://github.com/SansaZheng/KronosAD/blob/main/docs/knowledge_boundary_results_CN.md), [all84 records](https://github.com/SansaZheng/KronosAD/blob/main/results/knowledge_boundary_20261212/metrics.csv), [usage](https://github.com/SansaZheng/KronosAD/blob/main/docs/knowledge_boundary_usage_CN.md). Remote CSV, report and code verified. Main [CI run48928829024](https://github.com/SansaZheng/KronosAD/actions/runs/48928829024) passed. Local52 code/evidence checks; CQ72 full-data checks; four CQ and local21-record audits;24 checkpoints replayed on128 predetermined rows each.

F1 means before -> compact boundary: Sapienza7.93% ->22.73%; stock22.47% ->52.22%; crypto33.65% ->39.05%; TabFormer1.75% ->1.85%. Only crypto meets the fixed primary F1 interval+Holm criterion, while its AP falls. Three AP metrics decline; threshold-only wins on Sapienza/TabFormer. No uniform, zero-label, pretraining-specific or causal-knob improvement is claimed. Added correctness boundary is supervised; historical tests are retrospectively reused.

Market scientific source732df102d67ebac7289aa28001825efc98b80801; TabFormer storage-only source237670bf0a567156581c999caa6332dac0423a7f. All failures and the448545320-byte successful TabFormer recovery are recorded. Private complete row evidence/checkpoints remain under this checkout's ignored .local_data/cq_fetch/ and in CQ. No paid compute, no active jobs, no remaining authorized work.
