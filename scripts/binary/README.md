# Binary Vietnamese CS AI-Text Detection (`CA-PEFT-KD`)

This branch (`feat/binary-ca-peft-kd`) hosts the **2-label (`Human` vs. `AI`) passage-level** experimental suite for Vietnamese Computer Science theses, keeping legacy `main` completely untouched.

- **Clean 3-page PDF summary (tables + TikZ architecture + 2 minimalist figures):** [`results/binary_v1/paper_qwen_kd/paper_clean/Paper_Clean_Tables_Figures_CA_PEFT_KD.pdf`](../../results/binary_v1/paper_qwen_kd/paper_clean/Paper_Clean_Tables_Figures_CA_PEFT_KD.pdf)
- **Private Kaggle Dataset (data + final `S3` & `T2` checkpoints):** `https://www.kaggle.com/datasets/huyzzz2109/vn-cs-ai-text-binary-ca-peft-kd` *(request Collaborator access from repo owner)*

---

## 1. Key Verified Results (`A100-80GB`, 9 Unseen LLMs, Dev-Calibrated Thresholds)

| Model (Phase) | Unseen F1 | 3-Seed Mean ± Std | AUROC | Human Acc | TPR@1% FPR | AI Para. (P) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Z0` Fast-DetectGPT *(Zero-Shot)* | 0.4704 | — | 0.5016 | 0.8088 | 0.0119 | 0.2897 |
| `Z1` Log-Likelihood *(Zero-Shot)* | 0.5355 | — | 0.6082 | 0.7836 | 0.0052 | 0.4404 |
| `R01` TF-IDF+SVM | 0.8948 | — | 0.9589 | 0.9538 | 0.6224 | 0.6544 |
| `R02` TextCNN | 0.8912 | 0.8936 ± 0.0027 | 0.9637 | 0.9712 | 0.6486 | 0.6061 |
| `R03` BiLSTM | 0.8743 | 0.8666 ± 0.0073 | 0.9427 | 0.9173 | 0.5200 | 0.6691 |
| `R04` PhoBERT-v2 | 0.9439 | 0.9515 ± 0.0067 | 0.9911 | **0.9838** | 0.8367 | 0.7738 |
| `R05` Hybrid PhoBERT | 0.9504 | **0.9543 ± 0.0044** | 0.9901 | 0.9772 | 0.8568 | 0.8234 |
| **`S3` CA-PEFT-KD (Ours)** | **0.9574** | 0.9542 ± 0.0029 | **0.9929** | 0.9796 | **0.8715** | **0.8444** |

- **Paired document-cluster bootstrap (10,000 resamples, 37 Test theses):** `S3` vs `R04` `+1.35%` (`p = 0.0004`); `S3` vs `R05` `+0.70%` (`p = 0.0026`); `S3` vs `S5` (`Hybrid CA-PEFT-KD`, `T1 LoRA`, `0.9514`, 3-seed `0.9537 ± 0.0023`) `+0.60%` (`p = 0.0036`); `S3` vs Teacher `T2` (`Qwen2.5-3B DoRA`, `0.9353`) `+2.20%` (`p = 0.0002`).
- **Shortcut audits (`S3` Macro-F1):** `No-"Trong"` (`n=8,289`) = **`0.9454`** (`#1`, smallest drop `-1.20%`); `Len 80–140` (`n=4,544`) = **`0.9580`** (`+0.06%`).
- **Deployment efficiency:** Distilled `PhoBERT-v2` (`134M`, `0.439 ms/passage`) vs `Qwen2.5-3B DoRA` (`3.09B`, `8.103 ms/passage`) → **`22.97×` smaller** and **`18.48×` faster**.
- **4 clean 2-label CS evaluation suites (`S3` Macro-F1):** `Standard Test = 0.9574` · `Paraphrase-Only = 0.9228` · `Short 2-Sentence = 0.9270` · `Adv-Humanized = 0.7992` *(where `R05 Hybrid` achieves `0.8268`)*.

---

## 2. Quickstart for Teammates

### Clone branch & run offline unit tests
```bash
git clone -b feat/binary-ca-peft-kd https://github.com/XLaiHuy/-GIPS-DoRA.git
cd -GIPS-DoRA
pytest tests/test_binary_pipeline.py tests/test_paper_release_packaging.py -v
```

### Download dataset & checkpoints from Private Kaggle Dataset
```bash
pip install -q "kaggle>=1.8.0"
kaggle datasets download -d huyzzz2109/vn-cs-ai-text-binary-ca-peft-kd -p release_bundles/kaggle_binary_ca_peft_kd --unzip
mkdir -p data/binary_v1
cp release_bundles/kaggle_binary_ca_peft_kd/data/* data/binary_v1/
```

### Rebuild clean LaTeX tables, TikZ diagram & 3-page PDF locally (CPU only)
Requires `pdflatex` and `pdftoppm`:
```bash
python scripts/binary/build_clean_paper_assets.py
```

### Single-passage inference with distilled `S3` (`PhoBERT-v2`, 134M)
```python
import torch
from src.binary.encoding import encode, load_backbone
from src.binary.models import BinaryPEFTDetector
from src.binary.text_preprocess import normalize_surface_typography, word_segment

THRESH = 3.710542929292929  # Dev-calibrated threshold (S3 seed 42)
encoder, tokenizer = load_backbone("phobert")
model = BinaryPEFTDetector(encoder, "full_ft")
state = torch.load(
    "release_bundles/kaggle_binary_ca_peft_kd/checkpoints/S3_ca_peft_kd_phobert_seed42.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(state, strict=False)
model.eval()

raw = "Đoạn văn tiếng Việt học thuật cần kiểm tra..."
norm = normalize_surface_typography(raw)
row = {"text": norm, "text_wseg": word_segment(norm)}
toks, _ = encode([row], "phobert", tokenizer)
ids = toks[0].unsqueeze(0)
with torch.no_grad():
    logit = float(model(ids, ids.ne(tokenizer.pad_token_id).long()).item())
print(f"logit={logit:.3f} -> {'AI' if logit >= THRESH else 'Human'}")
```

---

## 3. Repository Layout (This Branch)

- `src/binary/`: Preprocessing, dataset loaders, `Qwen2.5-3B` Teacher (`qwen_teacher.py`), `CA-PEFT-KD` (`distill.py`), baseline & PEFT detectors (`models.py`), evaluation & bootstrap (`evaluator.py`).
- `scripts/binary/`: Training, evaluation, EDA, and LaTeX asset scripts (`run_qwen_teachers.py`, `run_peft_distill.py`, `eval_final_peft_kd.py`, `build_paper_qwen_kd_package.py`, `build_clean_paper_assets.py`).
- `results/binary_v1/paper_qwen_kd/paper_clean/`: **3 green-highlighted `booktabs` LaTeX tables**, **3 minimalist 2-label figures** (TikZ architecture, confusion matrix, low-FPR ROC), and **`Paper_Clean_Tables_Figures_CA_PEFT_KD.pdf`**.
- `results/binary_v1/a100_qwen_kd/`: Full lightweight A100 run logs, `eval_summary.json` files (3 seeds for `R02–R05`, `T0–T2`, `S0–S4`), and score arrays (no `.pt`/`.joblib`).
- `results/binary_v1/paper_v3/`: Earlier draft (`R16 GIPS-PairPhoBERT`) retained for advisor comparison.
