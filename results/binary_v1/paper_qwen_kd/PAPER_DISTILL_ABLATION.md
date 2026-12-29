# Distillation & Student Ablation (PhoBERT-v2) + Draft R16 Comparison

| Variant | Unseen F1 | AUROC | Human Acc | TPR@1% FPR | AI viết lại (P) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R04 PhoBERT-v2 | 0.9439 | 0.9911 | 0.9838 | 0.8367 | 0.7738 |
| S0 CA-KD from Qwen-Frozen | 0.9522 | 0.9895 | 0.9820 | 0.8630 | 0.8168 |
| S1 Vanilla PEFT-KD (no pair) | 0.9567 | 0.9929 | 0.9838 | 0.8769 | 0.8257 |
| S2 Pair-Only (no Teacher) | 0.9552 | 0.9917 | 0.9838 | 0.8943 | 0.8305 |
| S3 CA-PEFT-KD (Ours) | 0.9574 | 0.9929 | 0.9796 | 0.8715 | 0.8444 |
| S4 Student 12L-DoRA + CA-KD | 0.9496 | 0.9925 | 0.9838 | 0.8518 | 0.7986 |
