# HealthGuard Model — Accuracy Report

## Overall Score: 43.9% (18/41 correct)

---

## Language-by-Language Breakdown

| Language | Correct | Total | Accuracy | Rating |
|---|---|---|---|---|
| Hindi | 5 | 8 | **62.5%** | ⚠️ OK |
| Marathi | 4 | 7 | **57.1%** | ⚠️ OK |
| Bengali | 3 | 7 | **42.9%** | ❌ Poor |
| English | 4 | 12 | **33.3%** | ❌ Poor |
| Gujarati | 2 | 7 | **28.6%** | ❌ Poor |

---

## Per-Label Accuracy (All Languages Combined)

| Label | Correct | Total | Accuracy | Rating |
|---|---|---|---|---|
| **False** | 11 | 13 | **84.6%** | ⭐ Great |
| **True** | 6 | 16 | **37.5%** | ❌ Poor |
| **Misleading** | 1 | 12 | **8.3%** | ❌ Very Poor |

---

## Root Cause: The Model Is Heavily Biased Toward "False"

This is the single biggest issue. Looking at the raw outputs, the model classified **almost everything as "False"** with very high confidence (often 98–99%). This is a classic **class imbalance problem**.

### What happened:
- The model learned that predicting **"False"** is almost always "safe" because the training data likely had many more `False` examples.
- As a result, it now predicts `False` reflexively — even for clearly true factual claims like *"Vaccines build immunity"* or *"Exercise reduces heart disease risk."*
- **`Misleading`** (8.3% accuracy) is especially hurt — the model barely learned what "Misleading" means, probably because it was the rarest class in the training set.

### Evidence from test results:
```
[FAIL] Expected: True  → Got: False  Conf: 99.7%  [Vaccine factual]
[FAIL] Expected: True  → Got: False  Conf: 98.6%  [Exercise factual]
[FAIL] Expected: True  → Got: False  Conf: 99.8%  [Hand hygiene factual]
[FAIL] Expected: Misleading → Got: False  Conf: 99.7%  [Vitamin C misleading]
[FAIL] Expected: Misleading → Got: False  Conf: 99.8%  [Garlic cancer misleading]
```
The model is saying "I am 99.8% sure this is False" even for well-established medical facts. That's a red flag for bias, not genuine understanding.

---

## What the Model Does Well ✅

- **Detecting false claims (84.6%):** The model is genuinely good at spotting clear misinformation (e.g., "5G spreads COVID," "drinking bleach cures COVID"). This is its strongest skill.
- **Hindi language (62.5%):** Hindi performs best, likely because the training data had the most Hindi examples.
- **High-confidence false claims:** Dangerous misinformation (bleach, 5G, microchips) is caught almost perfectly.

---

## What the Model Struggles With ❌

| Problem | Languages Affected |
|---|---|
| Predicts "True" claims as "False" | All languages, especially Gujarati & English |
| Almost never predicts "Misleading" | All languages (8.3% overall) |
| Gujarati is the weakest language | Only 2/7 correct |
| Bengali vaccination claim fails | Misclassified as "False" at 94.8% confidence |

---

## Recommendations to Fix This

### 1. Fix Class Imbalance in Training Data (Most Important)
The training data likely has many more `False` examples than `True` or `Misleading`. Fix this by:
- **Oversampling** `True` and `Misleading` examples using `WeightedRandomSampler` in PyTorch
- **Adding more True/Misleading samples** to the training CSV

```python
# In training notebook — add class weights to the loss function
from torch.nn import CrossEntropyLoss
weights = torch.tensor([1.0, 3.0, 5.0])  # boost True and Misleading
loss_fn = CrossEntropyLoss(weight=weights)
```

### 2. Add More Gujarati Training Data
Gujarati scored the worst (28.6%). The training set likely had very few Gujarati examples.

### 3. Re-examine the "Misleading" Label
The model only got 1/12 Misleading correct. Check whether the training data for "Misleading" is large enough and whether the label boundaries are clearly defined.

### 4. Evaluate on the Actual Test Set
Run the model on `test.csv` (which is in your project folder) using the same pipeline to get the true held-out accuracy, since those samples were part of the original split.

---

> [!WARNING]
> The model is currently **not production-ready**. It should not be deployed to real users in its current state, as it will incorrectly label true health facts (like vaccine effectiveness) as "False" with very high confidence — which could itself spread misinformation.
