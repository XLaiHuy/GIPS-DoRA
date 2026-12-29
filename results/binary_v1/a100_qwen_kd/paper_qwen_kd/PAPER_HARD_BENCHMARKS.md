# Hard CS Benchmarks (Standard vs Paraphrase-Only vs Short 2-Sent vs Adversarial Humanized)

| Model | Standard F1 | Hard-Para F1 | Short-2Sent F1 | Adv-Humanized F1 | Stress p_light |
| --- | ---: | ---: | ---: | ---: | ---: |
| R01 TF-IDF + SVM | 0.8948 | 0.8226 | 0.8347 | 0.6957 | 0.1297 |
| R02 TextCNN | 0.8912 | 0.8194 | 0.8273 | 0.6331 | 0.0977 |
| R03 BiLSTM | 0.8743 | 0.7937 | 0.8317 | 0.6504 | 0.1937 |
| R04 PhoBERT-v2 | 0.9439 | 0.9013 | 0.9093 | 0.8137 | 0.1230 |
| R05 Hybrid PhoBERT | 0.9504 | 0.9125 | 0.9239 | 0.8268 | 0.1398 |
| T0 Qwen2.5-3B Frozen+Linear | 0.8799 | 0.8171 | 0.8229 | 0.6770 | 0.1409 |
| T1 Qwen2.5-3B + LoRA | 0.9372 | 0.8903 | 0.8936 | 0.7752 | 0.1336 |
| T2 Qwen2.5-3B + DoRA | 0.9353 | 0.8879 | 0.8911 | 0.7689 | 0.1246 |
| S0 CA-KD from Qwen-Frozen | 0.9522 | 0.9151 | 0.9186 | 0.7932 | 0.1151 |
| S1 Vanilla PEFT-KD (no pair) | 0.9567 | 0.9206 | 0.9263 | 0.7959 | 0.1342 |
| S2 Pair-Only (no Teacher) | 0.9552 | 0.9223 | 0.9246 | 0.8054 | 0.1123 |
| S3 CA-PEFT-KD (Ours) | 0.9574 | 0.9228 | 0.9270 | 0.7992 | 0.1415 |
| S4 Student 12L-DoRA + CA-KD | 0.9496 | 0.9107 | 0.9099 | 0.7681 | 0.0910 |
