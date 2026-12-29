# Main Results (Standard Test, 9 Unseen LLMs, Dev-Calibrated Threshold)

| Model | Unseen F1 | AUROC | Human Acc | TPR@1% FPR | AI viết lại (P) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R01 TF-IDF + SVM | 0.8948 | 0.9589 | 0.9538 | 0.6224 | 0.6544 |
| R02 TextCNN | 0.8912 | 0.9637 | 0.9712 | 0.6486 | 0.6061 |
| R03 BiLSTM | 0.8743 | 0.9427 | 0.9173 | 0.5200 | 0.6691 |
| R04 PhoBERT-v2 | 0.9439 | 0.9911 | 0.9838 | 0.8367 | 0.7738 |
| R05 Hybrid PhoBERT | 0.9504 | 0.9901 | 0.9772 | 0.8568 | 0.8234 |
| S3 CA-PEFT-KD (Ours) | 0.9574 | 0.9929 | 0.9796 | 0.8715 | 0.8444 |
