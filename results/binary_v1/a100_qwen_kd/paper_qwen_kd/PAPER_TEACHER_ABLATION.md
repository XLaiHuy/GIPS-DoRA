# Qwen2.5-3B Teacher Ablation (Frozen vs LoRA vs DoRA + Leave-Out Qwen3.8)

| Teacher | Trainable Params | Unseen F1 | No-Qwen3.8 F1 | AUROC | TPR@1% FPR | AI viết lại (P) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T0 Qwen2.5-3B Frozen+Linear | 6,145 | 0.8799 | 0.8773 | 0.9523 | 0.5718 | 0.6678 |
| T1 Qwen2.5-3B + LoRA | 1,644,545 | 0.9372 | 0.9348 | 0.9862 | 0.8118 | 0.7794 |
| T2 Qwen2.5-3B + DoRA | 1,681,409 | 0.9353 | 0.9330 | 0.9861 | 0.7990 | 0.7695 |
