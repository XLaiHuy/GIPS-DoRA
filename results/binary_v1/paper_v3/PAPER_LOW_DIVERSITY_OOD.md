# Low-Diversity OOD Audit (2-Seen → 9-Unseen LLMs) & Boundary Limits

| Fold / Model | Unseen F1 | AUROC | Human Acc | TPR@1% FPR | AI viết lại (P) | R_GIPS_repr % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 (DeepSeek + Llama) — TF-IDF + SVM | 0.8923 | 0.9559 | 0.9376 | 0.6185 | 0.6800 | -- |
| Fold 1 (DeepSeek + Llama) — PhoBERT-v2 | 0.9437 | 0.9922 | 0.9874 | 0.8749 | 0.7652 | 24.45 |
| Fold 1 (DeepSeek + Llama) — GIPS-PairPhoBERT | 0.9481 | 0.9924 | 0.9850 | 0.8446 | 0.7971 | 98.82 |
| Fold 2 (GLM-4 + GPT) — TF-IDF + SVM | 0.8708 | 0.9480 | 0.9532 | 0.5949 | 0.6084 | -- |
| Fold 2 (GLM-4 + GPT) — PhoBERT-v2 | 0.9428 | 0.9865 | 0.9766 | 0.7926 | 0.8184 | 12.77 |
| Fold 2 (GLM-4 + GPT) — GIPS-PairPhoBERT | 0.9469 | 0.9892 | 0.9808 | 0.8533 | 0.8219 | 99.20 |
| Fold 3 (Llama + Phi) — TF-IDF + SVM | 0.7571 | 0.9135 | 0.9802 | 0.3818 | 0.3124 | -- |
| Fold 3 (Llama + Phi) — PhoBERT-v2 | 0.8744 | 0.9826 | 0.9886 | 0.6920 | 0.5393 | 10.78 |
| Fold 3 (Llama + Phi) — GIPS-PairPhoBERT | 0.8799 | 0.9802 | 0.9886 | 0.7209 | 0.5727 | 99.24 |
| **3-Fold Mean — TF-IDF + SVM** | 0.8401 ± 0.0726 | 0.9391 ± 0.0226 | 0.9570 ± 0.0215 | 0.5317 ± 0.1304 | 0.5336 ± 0.1949 | -- |
| **3-Fold Mean — PhoBERT-v2** | 0.9203 ± 0.0398 | 0.9871 ± 0.0048 | 0.9842 ± 0.0066 | 0.7865 ± 0.0916 | 0.7076 ± 0.1482 | 16.00 |
| **3-Fold Mean — GIPS-PairPhoBERT** | 0.9250 ± 0.0391 | 0.9872 ± 0.0063 | 0.9848 ± 0.0039 | 0.8063 ± 0.0741 | 0.7306 ± 0.1373 | 99.09 |

## Per-Fold Cluster Bootstrap (`GIPS-PairPhoBERT` vs `PhoBERT-v2`, 37 Test Docs)

| Fold | Δ Unseen F1 | 95% CI | Two-sided p-value |
| --- | ---: | ---: | ---: |
| Fold 1 (DeepSeek + Llama) | +0.0044 | [-0.0005, +0.0104] | 0.0764 |
| Fold 2 (GLM-4 + GPT) | +0.0042 | [+0.0006, +0.0073] | 0.0214 |
| Fold 3 (Llama + Phi) | +0.0055 | [+0.0001, +0.0114] | 0.0454 |

## Real-World Boundary Audit (6 Main Models)

| Model | Stress p_light AI Recall | Non-CS Human Acc |
| --- | ---: | ---: |
| R01 TF-IDF + SVM | 0.1297 | 0.9647 |
| R02 TextCNN | 0.0870 | 0.9808 |
| R03 BiLSTM | 0.1567 | 0.9567 |
| R04 PhoBERT-v2 | 0.1471 | 0.9888 |
| R05 Hybrid PhoBERT | 0.1112 | 0.9952 |
| R16 GIPS-PairPhoBERT (Ours) | 0.1303 | 0.9936 |
