# 🧪 Health Fact-Checking Model Training & Comparison Pipeline

Welcome to the **Model Training & Comparison Pipeline** for Cross-Lingual Health Misinformation Detection.

This directory is completely self-contained. It contains all datasets, training scripts, comparison notebooks, and evaluation metrics needed to train and compare baseline vs. evidence-augmented models using multilingual transformers (**mBERT** and **MuRIL**) across 5 Indian regional languages: **English**, **Hindi**, **Marathi**, **Bengali**, and **Gujarati**.

---

## 📁 Directory Structure

```text
training_pipeline/
│
├── data/                                 # Datasets & Knowledge Base
│   ├── train.csv                         # Training split (claim + language + label)
│   ├── val.csv                           # Validation split
│   ├── test.csv                          # Test split (used for cross-lingual benchmarks)
│   ├── evidence_corpus.csv               # Medical literature corpus (12,021 passages)
│   └── claims_with_evidence.csv          # Pre-computed claims with retrieved evidence
│
├── notebooks/                            # Interactive Jupyter Notebooks
│   ├── HealthGuard_Train_and_Compare.ipynb # 🌟 RECOMMENDED: Unified Training & Comparison notebook
│   ├── healthguard_stage5_model_training.ipynb  # Stage 5 Veracity classification (MuRIL)
│   ├── healthguard_stage4_evidence_retrieval step4.ipynb # Stage 4 Dense retrieval
│   └── healthguard_stage3_normalization.ipynb   # Stage 3 Label alignment
│
├── results/                              # Benchmark CSV Reports
│   ├── model_comparison_overall.csv      # Baseline vs. Evidence-Augmented comparison
│   ├── baseline_per_language.csv         # Baseline breakdown across EN, HI, MR, BN, GU
│   └── evidence_augmented_per_language.csv # Evidence-Augmented breakdown across EN, HI, MR, BN, GU
│
├── scripts/
│   └── train_and_compare.py              # CLI automated training script
│
└── README.md                             # This documentation guide
```

---

## 🚀 Method 1: Train & Compare via Jupyter Notebook (Recommended)

Open `notebooks/HealthGuard_Train_and_Compare.ipynb` in VS Code, JupyterLab, or Google Colab.

### Features of the Notebook:
1. **Interactive Model Selection**: Switch backbones simply by editing:
   ```python
   MODEL_CHOICE = "mbert"  # Options: 'mbert' (bert-base-multilingual-cased) or 'muril' (google/muril-base-cased)
   ```
2. **Auto Path Detection**: Automatically discovers files in `../data/` or `./data/`. If run on Google Colab, it handles uploads cleanly.
3. **Dual Model Training**:
   - **Model 1 (Baseline)**: Fine-tunes on claim text only (`text_clean`).
   - **Model 2 (Evidence-Augmented)**: Fine-tunes on claim text concatenated with retrieved medical evidence (`text_clean [SEP] evidence_text`).
4. **Side-by-Side Comparison**:
   - Generates overall comparison table (Accuracy & Macro-F1).
   - Generates per-language breakdown for all 5 languages.
   - Plots comparison bar charts using `matplotlib`.
5. **One-Click Export**: Automatically packages the trained model weights into `./saved_models/` ready for the Streamlit dashboard.

---

## ⚡ Method 2: Train & Compare via Command Line (CLI)

You can also run the complete automated training and evaluation pipeline directly from the terminal.

### 1. Train mBERT (Baseline & Evidence-Augmented)
```bash
python scripts/train_and_compare.py --model mbert --epochs 3 --batch_size 16 --lr 2e-5
```

### 2. Train MuRIL (Baseline & Evidence-Augmented)
```bash
python scripts/train_and_compare.py --model muril --epochs 3 --batch_size 16 --lr 2e-5
```

### CLI Arguments:
| Argument | Default | Description |
|---|---|---|
| `--model` | `mbert` | Transformer backbone (`mbert` or `muril`) |
| `--epochs` | `3` | Number of training epochs |
| `--batch_size` | `16` | Per-device training batch size |
| `--lr` | `2e-5` | Learning rate with AdamW |
| `--max_length` | `256` | Maximum tokenized sequence length |
| `--output_dir` | `./saved_models` | Directory to save checkpoints and final model |
| `--results_dir`| `../results` | Directory to output comparison CSVs |

---

## 📊 How Models Are Compared

Both training approaches evaluate models on the identical 20% test split (`test.csv`):

1. **Overall Performance**:
   - **Accuracy**: Percentage of correct predictions across True, False, and Misleading classes.
   - **Macro-F1**: Unweighted mean of F1 scores across classes, penalizing class imbalance.
2. **Cross-Lingual Generalization**:
   - Test performance is evaluated individually for each language subset:
     - `en` (English)
     - `hi` (Hindi)
     - `mr` (Marathi)
     - `bn` (Bengali)
     - `gu` (Gujarati)
3. **Evidence Augmentation Gain**:
   - Calculated as:
     $$\Delta \text{F1} = \text{Macro-F1}_{\text{Evidence}} - \text{Macro-F1}_{\text{Baseline}}$$
   - Typical results show significant gains on Indic languages (e.g., Bengali +12.2%, Marathi +5.1%, Gujarati +2.7%).

---

## 🔄 How to Use Newly Trained Weights in the Live Dashboard (`app.py`)

Once your training finishes, your deployable model will be saved at:
- `saved_models/mbert_evidence_final/` (or `saved_models/muril_evidence_final/`)

To activate the newly trained model in the Streamlit Fact-Checking dashboard:
1. Replace the existing `mbert_evidence_final` folder in your project root:
   ```bash
   # From project root:
   Copy-Item -Recurse -Force training_pipeline/scripts/saved_models/mbert_evidence_final/* mbert_evidence_final/
   ```
2. Or change `MODEL_PATH` in `app.py`:
   ```python
   MODEL_PATH = "training_pipeline/scripts/saved_models/mbert_evidence_final"
   ```
3. Restart the Streamlit app:
   ```bash
   streamlit run app.py
   ```

