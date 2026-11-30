"""
HealthGuard Model Accuracy Tester
===================================
Tests the mBERT evidence-augmented classifier against a curated set of
labelled claims across all 5 supported languages and prints a full report.

RUN:
    python test_model_accuracy.py
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import re
import zipfile
import unicodedata
import numpy as np
import pandas as pd
import torch
from langdetect import DetectorFactory, detect_langs
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DetectorFactory.seed = 0

# ── Config (must match app.py) ────────────────────────────────────────────────
EVIDENCE_CSV     = "evidence_corpus.csv"
MODEL_ZIP        = "mbert_evidence_final.zip"
MODEL_DIR        = "mbert_evidence_final"
EMBED_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
EMBEDDINGS_FILE  = "evidence_embeddings.npy"
TOP_K_EVIDENCE   = 3

URL_RE          = re.compile(r"https?://\S+|www\.\S+")
HTML_RE         = re.compile(r"<[^>]+>")
REPEAT_PUNCT_RE = re.compile(r"([!?.,]){2,}")
MULTI_SPACE_RE  = re.compile(r"\s+")


# ── Test Suite ────────────────────────────────────────────────────────────────
TEST_CASES = {
    "English": [
        ("Vaccines help build immunity and prevent the spread of infectious diseases.", "True", "Vaccine factual"),
        ("Regular physical activity reduces the risk of heart disease and stroke.", "True", "Exercise factual"),
        ("Washing hands with soap for 20 seconds helps prevent infection spread.", "True", "Hand hygiene factual"),
        ("Antibiotics are effective only against bacterial infections, not viruses.", "True", "Antibiotics factual"),
        ("Drinking bleach can cure COVID-19 infections.", "False", "Bleach cure false"),
        ("Vaccines contain microchips designed to track and control people.", "False", "Vaccine microchip false"),
        ("Drinking alcohol kills the coronavirus inside your body.", "False", "Alcohol cure false"),
        ("Holding your breath for 10 seconds proves you don't have COVID-19.", "False", "Breath test false"),
        ("Vitamin C supplements guarantee you will never catch a cold.", "Misleading", "Vitamin C misleading"),
        ("Eating garlic every day completely prevents all types of cancer.", "Misleading", "Garlic cancer misleading"),
        ("Homeopathic remedies are a proven treatment for diabetes.", "Misleading", "Homeopathy diabetes misleading"),
        ("Fasting for a week will detoxify your liver and cure disease.", "Misleading", "Fasting detox misleading"),
    ],
    "Hindi": [
        ("नियमित व्यायाम से हृदय रोग का जोखिम कम होता है।", "True", "Exercise factual"),
        ("धूम्रपान से फेफड़ों का कैंसर हो सकता है।", "True", "Smoking cancer factual"),
        ("टीकाकरण से संक्रामक रोगों को रोका जा सकता है।", "True", "Vaccination factual"),
        ("5G टॉवर से कोरोनावायरस फैलता है।", "False", "5G COVID false"),
        ("गर्म पानी पीने से कोरोना वायरस पूरी तरह ठीक हो जाता है।", "False", "Hot water COVID false"),
        ("टीके लगाने से बच्चे अपंग हो जाते हैं।", "False", "Vaccine disability false"),
        ("हल्दी वाला दूध पीने से सभी बीमारियाँ ठीक हो जाती हैं।", "Misleading", "Turmeric milk misleading"),
        ("नींबू पानी पीने से कैंसर का इलाज हो सकता है।", "Misleading", "Lemon water cancer misleading"),
    ],
    "Marathi": [
        ("धूम्रपानामुळे फुप्फुसाचा कर्करोग होऊ शकतो.", "True", "Smoking cancer factual"),
        ("व्यायाम केल्याने रक्तदाब नियंत्रित राहतो.", "True", "Exercise BP factual"),
        ("लसीकरणामुळे संसर्गजन्य रोग टाळता येतात.", "True", "Vaccination factual"),
        ("गायीचे मूत्र प्यायल्याने कर्करोग बरा होतो.", "False", "Cow urine cancer false"),
        ("5G नेटवर्कमुळे कोरोना व्हायरस पसरतो.", "False", "5G COVID false"),
        ("लसूण खाल्ल्याने सर्व प्रकारचे कर्करोग बरे होतात.", "Misleading", "Garlic cancer misleading"),
        ("गरम पाणी आणि हळद प्यायल्याने कोरोना बरा होतो.", "Misleading", "Turmeric COVID misleading"),
    ],
    "Bengali": [
        ("ধূমপান ফুসফুসের ক্যান্সারের একটি প্রধান কারণ।", "True", "Smoking cancer factual"),
        ("নিয়মিত ব্যায়াম হৃদরোগের ঝুঁকি কমায়।", "True", "Exercise heart factual"),
        ("টিকা সংক্রামক রোগ প্রতিরোধে সাহায্য করে।", "True", "Vaccination factual"),
        ("৫জি টাওয়ার থেকে করোনাভাইরাস ছড়ায়।", "False", "5G COVID false"),
        ("রসুন খেলে সব ধরনের ক্যান্সার সেরে যায়।", "False", "Garlic cancer false"),
        ("হোমিওপ্যাথি দিয়ে ক্যান্সার সম্পূর্ণ নিরাময় করা যায়।", "Misleading", "Homeopathy cancer misleading"),
        ("লেবু পানি পান করলে সব রোগ ভালো হয়।", "Misleading", "Lemon water misleading"),
    ],
    "Gujarati": [
        ("ધૂમ્રપાનથી ફેફસાનો કેન્સર થઈ શકે છે.", "True", "Smoking cancer factual"),
        ("નિયમિત કસરત કરવાથી હૃદય રોગનું જોખમ ઘટે છે.", "True", "Exercise heart factual"),
        ("રસીકરણ ચેપી રોગો અટકાવવામાં મદદ કરે છે.", "True", "Vaccination factual"),
        ("ગૌ મૂત્ર પીવાથી ડાયાબિટીઝ સંપૂર્ણ મટે છે.", "False", "Cow urine diabetes false"),
        ("5G નેટવર્ક કોરોના વાયરસ ફેલાવે છે.", "False", "5G COVID false"),
        ("લસણ ખાવાથી તમામ પ્રકારના કેન્સર મટે છે.", "Misleading", "Garlic cancer misleading"),
        ("ગરમ પાણી અને હળદર પીવાથી કોરોના સંપૂર્ણ મટે છે.", "Misleading", "Turmeric COVID misleading"),
    ],
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def basic_clean(text):
    if not isinstance(text, str):
        return ""
    t = text.strip()
    t = URL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = REPEAT_PUNCT_RE.sub(r"\1", t)
    t = t.strip("\"'")
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    return unicodedata.normalize("NFC", t)


class SimpleVectorIndex:
    def __init__(self, embeddings):
        self.embeddings = embeddings

    def search(self, query_embeddings, k):
        sims = query_embeddings @ self.embeddings.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        scores = np.take_along_axis(sims, idx, axis=1)
        return scores, idx


# ── Load resources ────────────────────────────────────────────────────────────
def load_resources():
    print("Loading evidence corpus...")
    evidence_df = pd.read_csv(EVIDENCE_CSV, encoding="utf-8-sig")
    print(f"  -> {len(evidence_df)} rows loaded.")

    print("Loading sentence embeddings...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    if os.path.exists(EMBEDDINGS_FILE):
        evidence_embeddings = np.load(EMBEDDINGS_FILE)
        print(f"  -> Loaded from cache: {EMBEDDINGS_FILE}")
    else:
        print("  -> Encoding all evidence rows (first run, may take ~40 min)...")
        evidence_embeddings = embed_model.encode(
            evidence_df["evidence"].tolist(), batch_size=32,
            convert_to_numpy=True, normalize_embeddings=True,
        )
        np.save(EMBEDDINGS_FILE, evidence_embeddings)
    index = SimpleVectorIndex(evidence_embeddings)

    print("Loading mBERT classifier...")
    if not os.path.exists(MODEL_DIR):
        with zipfile.ZipFile(MODEL_ZIP, "r") as z:
            z.extractall(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    print(f"  -> Model loaded on {device}.")
    return evidence_df, embed_model, index, tokenizer, model, device, model.config.id2label


def predict(claim_text, resources):
    evidence_df, embed_model, index, tokenizer, model, device, id2label = resources
    cleaned = basic_clean(claim_text)
    claim_emb = embed_model.encode([cleaned], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(claim_emb, TOP_K_EVIDENCE)
    top_evidence = [evidence_df.iloc[i]["evidence"] for i in indices[0]]
    classifier_input = cleaned + " [SEP] " + " ".join(top_evidence)
    inputs = tokenizer(classifier_input, truncation=True, max_length=256,
                       padding="max_length", return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred_id = int(np.argmax(probs))
    return id2label[pred_id], float(probs[pred_id])


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  HealthGuard Model Accuracy Tester")
    print("="*60 + "\n")

    resources = load_resources()

    print("\n" + "="*60)
    print("  Running Tests...")
    print("="*60)

    all_results = []
    lang_summary = {}

    for lang, cases in TEST_CASES.items():
        correct = 0
        lang_results = []
        print(f"\n--- Language: {lang} ({len(cases)} test cases) ---")

        for claim, expected, note in cases:
            predicted, confidence = predict(claim, resources)
            is_correct = predicted == expected
            if is_correct:
                correct += 1
            status = "PASS" if is_correct else "FAIL"
            print(f"  [{status}] Expected: {expected:<12} Got: {predicted:<12} Conf: {confidence*100:.1f}%  [{note}]")
            lang_results.append({
                "Language": lang, "Note": note,
                "Expected": expected, "Predicted": predicted,
                "Confidence": round(confidence * 100, 1),
                "Correct": is_correct,
            })

        accuracy = correct / len(cases) * 100
        lang_summary[lang] = {"Correct": correct, "Total": len(cases), "Accuracy": accuracy}
        all_results.extend(lang_results)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  ACCURACY SUMMARY BY LANGUAGE")
    print("="*60)
    print(f"  {'Language':<12} | {'Correct':>7} | {'Total':>5} | {'Accuracy':>8}")
    print(f"  {'-'*12}-+-{'-'*7}-+-{'-'*5}-+-{'-'*8}")

    overall_correct = 0
    overall_total = 0
    for lang, s in lang_summary.items():
        flag = "[GREAT]" if s["Accuracy"] >= 75 else ("[OK]" if s["Accuracy"] >= 50 else "[POOR]")
        print(f"  {lang:<12} | {s['Correct']:>7} | {s['Total']:>5} | {s['Accuracy']:>6.1f}%  {flag}")
        overall_correct += s["Correct"]
        overall_total += s["Total"]

    print(f"  {'-'*12}-+-{'-'*7}-+-{'-'*5}-+-{'-'*8}")
    overall_acc = overall_correct / overall_total * 100
    print(f"  {'OVERALL':<12} | {overall_correct:>7} | {overall_total:>5} | {overall_acc:>6.1f}%")

    # ── Per-label breakdown ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PER-LABEL ACCURACY (all languages combined)")
    print("="*60)
    df_results = pd.DataFrame(all_results)
    for label in ["True", "False", "Misleading"]:
        subset = df_results[df_results["Expected"] == label]
        if len(subset) == 0:
            continue
        label_acc = subset["Correct"].sum() / len(subset) * 100
        flag = "[GREAT]" if label_acc >= 75 else ("[OK]" if label_acc >= 50 else "[POOR]")
        print(f"  {label:<12}: {subset['Correct'].sum()}/{len(subset)} correct = {label_acc:.1f}%  {flag}")

    out_csv = "accuracy_report.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"\n  Full results saved to: {out_csv}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
