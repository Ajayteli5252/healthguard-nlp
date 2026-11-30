"""
Model Training & Comparison Pipeline
====================================
End-to-End training and comparative evaluation of Baseline vs. Evidence-Augmented models.
Supports:
  - mBERT: 'bert-base-multilingual-cased'
  - MuRIL: 'google/muril-base-cased'

Usage:
  python train_and_compare.py --model mbert --epochs 3 --batch_size 16
  python train_and_compare.py --model muril --epochs 3 --batch_size 16
"""

import argparse
import os
import shutil
import sys
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from sentence_transformers import SentenceTransformer

# Disable TF warnings & enable PyTorch backend
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

LABEL2ID = {"True": 0, "False": 1, "Misleading": 2}
ID2LABEL = {0: "True", 1: "False", 2: "Misleading"}

MODEL_REGISTRY = {
    "mbert": "bert-base-multilingual-cased",
    "muril": "google/muril-base-cased",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train and Compare Fact-Checking Models")
    parser.add_argument(
        "--model",
        type=str,
        default="mbert",
        choices=["mbert", "muril"],
        help="Transformer backbone to fine-tune (mbert or muril)",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per device")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--data_dir", type=str, default="../data", help="Path to data directory")
    parser.add_argument("--results_dir", type=str, default="../results", help="Path to results directory")
    parser.add_argument("--output_dir", type=str, default="./saved_models", help="Path to save models")
    parser.add_argument("--train_both", action="store_true", default=True, help="Train both Baseline & Evidence-Augmented")
    return parser.parse_args()


def load_datasets(data_dir):
    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "val.csv")
    test_path = os.path.join(data_dir, "test.csv")
    evidence_path = os.path.join(data_dir, "evidence_corpus.csv")

    for p in [train_path, val_path, test_path, evidence_path]:
        if not os.path.exists(p):
            # Fallback to local script relative path
            fallback = os.path.join("training_pipeline", "data", os.path.basename(p))
            if os.path.exists(fallback):
                p = fallback
            else:
                raise FileNotFoundError(f"Missing required dataset: {p}")

    print("Loading splits from:", data_dir)
    train_df = pd.read_csv(train_path, encoding="utf-8-sig")
    val_df = pd.read_csv(val_path, encoding="utf-8-sig")
    test_df = pd.read_csv(test_path, encoding="utf-8-sig")
    evidence_df = pd.read_csv(evidence_path, encoding="utf-8-sig")

    for df in [train_df, val_df, test_df]:
        df["label_id"] = df["unified_label"].map(LABEL2ID)

    return train_df, val_df, test_df, evidence_df


def attach_evidence_if_needed(train_df, val_df, test_df, evidence_df):
    """Retrieves and attaches top-3 evidence passages to each claim."""
    if "evidence_text" in train_df.columns and "evidence_text" in test_df.columns:
        print("✓ Pre-computed evidence already attached.")
        return train_df, val_df, test_df

    print("\n[Step 2/5] Embedding evidence corpus & retrieving top-3 evidence passages...")
    embed_model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

    evidence_texts = evidence_df["evidence"].astype(str).tolist()
    evidence_embs = embed_model.encode(
        evidence_texts, batch_size=32, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True
    )

    def retrieve_for_split(df, name):
        texts = df["text_clean"].astype(str).tolist()
        q_embs = embed_model.encode(
            texts, batch_size=32, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True
        )
        sims = q_embs @ evidence_embs.T
        top3_idx = np.argsort(-sims, axis=1)[:, :3]

        ev_list = []
        for row_i in range(len(df)):
            passages = [evidence_df.iloc[i]["evidence"] for i in top3_idx[row_i]]
            ev_list.append(" ".join(passages))

        df_out = df.copy()
        df_out["evidence_text"] = ev_list
        return df_out

    train_df = retrieve_for_split(train_df, "train")
    val_df = retrieve_for_split(val_df, "val")
    test_df = retrieve_for_split(test_df, "test")
    return train_df, val_df, test_df


def create_hf_dataset(df, tokenizer, use_evidence=False, max_length=256):
    if use_evidence:
        texts = (df["text_clean"].astype(str) + " [SEP] " + df["evidence_text"].astype(str)).tolist()
    else:
        texts = df["text_clean"].astype(str).tolist()

    ds = Dataset.from_dict({
        "text": texts,
        "label": df["label_id"].tolist(),
        "language": df["language"].tolist(),
    })

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length, padding="max_length")

    ds = ds.map(tokenize_fn, batched=True)
    ds = ds.remove_columns(["text"])
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"], output_all_columns=True)
    return ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "macro_f1": macro_f1}


def train_single_model(model_name_or_path, train_ds, val_ds, output_dir, epochs=3, batch_size=16, lr=2e-5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nInitializing model {model_name_or_path} on {device}...")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print(f"Starting training ({epochs} epochs)...")
    trainer.train()
    return trainer, model


def evaluate_model(trainer, test_ds, test_df, model_tag):
    preds_output = trainer.predict(test_ds)
    preds = np.argmax(preds_output.predictions, axis=-1)
    labels = preds_output.label_ids

    overall_acc = accuracy_score(labels, preds)
    overall_f1 = f1_score(labels, preds, average="macro", zero_division=0)

    print(f"\n==========================================")
    print(f" {model_tag.upper()} TEST SET RESULTS")
    print(f"==========================================")
    print(f"Overall Accuracy: {overall_acc:.4f} ({overall_acc*100:.1f}%)")
    print(f"Overall Macro-F1: {overall_f1:.4f}")
    print("------------------------------------------")

    lang_rows = []
    for lang in sorted(test_df["language"].unique()):
        mask = [l == lang for l in test_ds["language"]]
        sub_labels = labels[mask]
        sub_preds = preds[mask]
        l_acc = accuracy_score(sub_labels, sub_preds)
        l_f1 = f1_score(sub_labels, sub_preds, average="macro", zero_division=0)
        print(f"  [{lang}] n={len(sub_labels):<4} | Accuracy: {l_acc:.4f} | Macro-F1: {l_f1:.4f}")
        lang_rows.append({
            "language": lang,
            "n": len(sub_labels),
            "accuracy": round(l_acc, 4),
            "macro_f1": round(l_f1, 4),
        })

    return {"accuracy": overall_acc, "macro_f1": overall_f1}, pd.DataFrame(lang_rows)


def main():
    args = parse_args()
    model_hf_name = MODEL_REGISTRY[args.model]

    print("\n" + "=" * 60)
    print(f"  FACT-CHECKING PIPELINE: {args.model.upper()} ({model_hf_name})")
    print("=" * 60)

    # 1. Load data
    train_df, val_df, test_df, evidence_df = load_datasets(args.data_dir)

    # 2. Attach evidence
    train_df, val_df, test_df = attach_evidence_if_needed(train_df, val_df, test_df, evidence_df)

    # 3. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_hf_name)

    # 4. Create datasets
    print("\nTokenizing Baseline datasets (Claim only)...")
    train_ds_base = create_hf_dataset(train_df, tokenizer, use_evidence=False, max_length=args.max_length)
    val_ds_base = create_hf_dataset(val_df, tokenizer, use_evidence=False, max_length=args.max_length)
    test_ds_base = create_hf_dataset(test_df, tokenizer, use_evidence=False, max_length=args.max_length)

    print("Tokenizing Evidence-Augmented datasets (Claim + Evidence)...")
    train_ds_ev = create_hf_dataset(train_df, tokenizer, use_evidence=True, max_length=args.max_length)
    val_ds_ev = create_hf_dataset(val_df, tokenizer, use_evidence=True, max_length=args.max_length)
    test_ds_ev = create_hf_dataset(test_df, tokenizer, use_evidence=True, max_length=args.max_length)

    # 5. Train Baseline
    base_dir = os.path.join(args.output_dir, f"{args.model}_baseline")
    trainer_base, _ = train_single_model(
        model_hf_name, train_ds_base, val_ds_base, base_dir,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
    )
    base_overall, base_lang_df = evaluate_model(trainer_base, test_ds_base, test_df, f"{args.model} Baseline (Claim Only)")

    # 6. Train Evidence-Augmented
    ev_dir = os.path.join(args.output_dir, f"{args.model}_evidence")
    trainer_ev, _ = train_single_model(
        model_hf_name, train_ds_ev, val_ds_ev, ev_dir,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
    )
    ev_overall, ev_lang_df = evaluate_model(trainer_ev, test_ds_ev, test_df, f"{args.model} Evidence-Augmented")

    # 7. Compare & Export Summary
    comparison_df = pd.DataFrame([
        {"Model": f"{args.model.upper()} Baseline (claim only)", "Accuracy": round(base_overall["accuracy"], 4), "Macro-F1": round(base_overall["macro_f1"], 4)},
        {"Model": f"{args.model.upper()} Evidence-augmented", "Accuracy": round(ev_overall["accuracy"], 4), "Macro-F1": round(ev_overall["macro_f1"], 4)},
    ])

    print("\n" + "=" * 60)
    print("  FINAL COMPARISON TABLE")
    print("=" * 60)
    print(comparison_df.to_string(index=False))

    os.makedirs(args.results_dir, exist_ok=True)
    comp_file = os.path.join(args.results_dir, f"{args.model}_comparison_overall.csv")
    base_file = os.path.join(args.results_dir, f"{args.model}_baseline_per_language.csv")
    ev_file = os.path.join(args.results_dir, f"{args.model}_evidence_per_language.csv")

    comparison_df.to_csv(comp_file, index=False)
    base_lang_df.to_csv(base_file, index=False)
    ev_lang_df.to_csv(ev_file, index=False)
    print(f"\n✓ Saved evaluation metrics to: {args.results_dir}/")

    # 8. Save final deployable model
    final_save_dir = os.path.join(args.output_dir, f"{args.model}_evidence_final")
    trainer_ev.save_model(final_save_dir)
    tokenizer.save_pretrained(final_save_dir)
    print(f"✓ Saved final evidence-augmented model to: {final_save_dir}")


if __name__ == "__main__":
    main()

