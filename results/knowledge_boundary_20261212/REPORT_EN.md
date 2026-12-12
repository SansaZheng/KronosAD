# Paired knowledge-boundary comparison

The frozen KronosAD autoencoder and POT are label-blind. The added correctness probes and validation operating points are supervised. This is retrospective evaluation on previously inspected historical test partitions, not prospective validation, native OHLC forecasting, or evidence of causal activation knobs.

| Task | Before F1 (%) | After F1 (%) | Delta (pp) | Before AP (%) | After AP (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| sapienza_15S | 7.93 | 22.73 | 14.80 | 53.64 | 21.82 |
| sd_stock | 22.47 | 52.22 | 29.75 | 54.47 | 57.76 |
| sd_crypto | 33.65 | 39.05 | 5.40 | 35.58 | 20.25 |
| tabformer | 1.75 | 1.85 | 0.10 | 0.69 | 0.22 |

All84 records and negative results are retained. Compare the compact correction against validation-only thresholding, the same-label score-only boundary, and the matched random backbone before attributing gains to hidden states or pretraining. Group uncertainty assumes approximate independent/exchangeable groups; the six-sequence stock test is particularly limited.

All four mean F1 values increased, but this does not establish uniform or robust detection improvement. Only SD crypto satisfied the predeclared primary F1 condition (positive95% group/seed interval and Holm-adjusted p<0.05), while its AP fell. Sapienza and TabFormer were beaten by validation-only thresholding; their AP also declined. Stock improved mean F1/AP, but its six-group test remained inconclusive (Holm p=0.125). These are supervised correctness corrections of an unsupervised base, not label-free enhancements or causal-knob evidence.

The market tasks ran source732df102d67ebac7289aa28001825efc98b80801. TabFormer reran the same numerical recipe at237670bf0a567156581c999caa6332dac0423a7f solely to fit CQ's500MiB collection cap; native probe logits/frozen conversion replace redundant sigmoid arrays. All84 full-test records were independently checked on CQ and locally, including24 checkpoint replays of128 predetermined rows each. Raw data/row evidence stay private; every aggregate and regression is published.
