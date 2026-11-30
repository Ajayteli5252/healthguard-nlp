"""
Fact-Checking System
====================
Cross-Lingual Health Misinformation Detection in Indian Regional Languages
Using Medical Evidence Retrieval.

Supported Languages: English, Hindi, Marathi, Bengali, Gujarati.
Backend Model: Fine-tuned mBERT (bert-base-multilingual-cased) + MPNet Retrieval.
"""

import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
import zipfile

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import numpy as np
import pandas as pd
import streamlit as st
import torch
from langdetect import DetectorFactory, detect_langs
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DetectorFactory.seed = 0

# ----------------------------------------------------------------------
# 1. Page Configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Fact-Checking System",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------
# 2. Config & Knowledge Base Constants
# ----------------------------------------------------------------------
EVIDENCE_CSV = "evidence_corpus.csv"
MODEL_ZIP = "mbert_evidence_final.zip"
MODEL_DIR = "mbert_evidence_final"
EMBED_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
EMBEDDINGS_FILE = "evidence_embeddings.npy"
TOP_K_EVIDENCE = 3
MIN_LANG_CONFIDENCE = 0.50

SUPPORTED_LANGUAGES = {"en", "hi", "mr", "bn", "gu"}
LANG_NAMES = {
    "en": "English",
    "hi": "Hindi (हिंदी)",
    "mr": "Marathi (मराठी)",
    "bn": "Bengali (বাংলা)",
    "gu": "Gujarati (ગુજરાતી)",
}

STRONG_KEYWORDS = {
    "en": [
        "vaccine", "vaccination", "disease", "cancer", "cure", "cures", "remedy", "treatment",
        "medicine", "infection", "symptom", "immunity", "diabetes", "blood pressure",
        "ayurved", "herbal", "therapy", "surgery", "diagnosis", "disorder",
        "corona", "covid", "coronavirus", "virus", "fever", "cough", "antibiotic",
        "mental health", "contact tracing", "case investigation", "public health",
        "outbreak", "pandemic", "epidemic", "quarantine", "oncology",
        "tumor", "cholesterol", "heart", "stroke", "garlic", "turmeric", "vitamin"
    ],
    "hi": [
        "वैक्सीन", "टीका", "बीमारी", "कैंसर", "इलाज", "उपचार", "दवा", "संक्रमण",
        "लक्षण", "रोग", "आयुर्वेद", "जड़ी बूटी", "थेरेपी", "सर्जरी", "बीमार",
        "कोरोना", "कोविड", "ठीक हो", "ठीक कर", "बुखार", "खांसी", "वायरस", "डायबिटीज",
        "मानसिक स्वास्थ्य", "महामारी", "सार्वजनिक स्वास्थ्य", "संगरोध", "क्वारंटाइन", "स्वास्थ्य"
    ],
    "mr": [
        "लस", "लसीकरण", "आजार", "कर्करोग", "उपचार", "औषध", "संसर्ग", "लक्षण",
        "रोग", "आयुर्वेद", "औषधी वनस्पती", "थेरपी", "शस्त्रक्रिया", "ताप", "विषाणू",
        "कोरोना", "कोविड", "बरा हो", "बरे हो", "आरोग्य", "मधुमेह",
        "मानसिक आरोग्य", "महामारी", "साथरोग", "सार्वजनिक आरोग्य", "विलगीकरण"
    ],
    "bn": [
        "ভ্যাকসিন", "টিকা", "রোগ", "ক্যান্সার", "চিকিৎসা", "ঔষধ", "ওষুধ",
        "সংক্রমণ", "লক্ষণ", "আয়ুর্বেদ", "থেরাপি", "অস্ত্রোপচার", "অসুস্থ",
        "করোনা", "কোভিড", "সেরে যায়", "সারিয়ে", "জ্বর", "ভাইরাস", "ডায়াবেটিস",
        "মানসিক স্বাস্থ্য", "মহামারী", "জনস্বাস্থ্য", "কোয়ারেন্টাইন", "স্বাস্থ্য"
    ],
    "gu": [
        "રસી", "રસીકરણ", "રોગ", "કેન્સર", "સારવાર", "દવા", "ચેપ", "લક્ષણ",
        "આયુર્વેદ", "ઉપચાર", "શસ્ત્રક્રિયા", "બીમાર", "તાવ", "વાયરસ", "ડાયાબિટીસ",
        "કોરોના", "કોવિડ", "મટે છે", "મટાડ", "આરોગ્ય",
        "માનસિક સ્વાસ્થ્ય", "મહામારી", "જાહેર આરોગ્ય", "કોરેન્ટાઇન"
    ],
}

WEAK_KEYWORDS = {
    "en": ["doctor", "hospital", "patient", "drug", "health", "body", "diet", "water", "blood", "pain"],
    "hi": ["डॉक्टर", "अस्पताल", "मरीज़", "मरीज", "सेहत", "शरीर", "खून", "दर्द", "पानी"],
    "mr": ["डॉक्टर", "रुग्णालय", "रुग्ण", "शरीर", "रक्त", "वेदना", "पाणी"],
    "bn": ["ডাক্তার", "হাসপাতাল", "রোগী", "শরীর", "রক্ত", "ব্যথা", "পানি", "জল"],
    "gu": ["ડોક્ટર", "હોસ્પિટલ", "દર્દી", "શરીર", "લોહી", "દુખાવો", "પાણી"],
}

EXCLUDE_KEYWORDS = [
    "bollywood", "hollywood", "actor", "actress", "बॉलीवुड", "हॉलीवुड",
    "cricket", "football", "क्रिकेट", "election", "minister", "चुनाव", "मंत्री",
    "box office", "ipl", "world cup", "stock market", "sensex", "nifty"
]

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
REPEAT_PUNCT_RE = re.compile(r"([!?.,]){2,}")
MULTI_SPACE_RE = re.compile(r"\s+")

# ----------------------------------------------------------------------
# 3. Clean, Human-Friendly Styling
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Clean container padding & alignment */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 840px;
    }

    /* Keyframe Animations */
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes fadeInDown {
        0% { opacity: 0; transform: translateY(-12px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInUp {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes expandLine {
        0% { width: 0%; opacity: 0; }
        100% { width: 100%; opacity: 1; }
    }
    @keyframes pulseIcon {
        0%, 100% { transform: scale(1); filter: drop-shadow(0 0 2px rgba(56, 189, 248, 0.3)); }
        50% { transform: scale(1.07); filter: drop-shadow(0 0 10px rgba(56, 189, 248, 0.65)); }
    }
    @keyframes slideInUp {
        0% { opacity: 0; transform: translateY(12px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    /* Balanced, Animated Header */
    .header-box {
        text-align: center;
        padding-bottom: 1.2rem;
        margin-bottom: 1.8rem;
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
    }
    .title-icon {
        display: inline-block;
        animation: pulseIcon 3s infinite ease-in-out;
    }
    .title-text {
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #38bdf8 100%);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradientShift 6s ease infinite, fadeInDown 0.8s ease-out;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #94a3b8;
        line-height: 1.6;
        margin: 0 auto;
        max-width: 720px;
        animation: fadeInUp 0.9s ease-out 0.15s both;
    }
    .accent-line {
        height: 3px;
        max-width: 380px;
        margin: 16px auto 0 auto;
        background: linear-gradient(90deg, transparent, #38bdf8, #818cf8, transparent);
        border-radius: 999px;
        animation: expandLine 1.1s cubic-bezier(0.16, 1, 0.3, 1) 0.3s both;
    }

    /* Primary Button Polish & Hover Animation */
    div.stButton > button[kind="primary"] {
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.65rem 1.4rem !important;
        border-radius: 8px !important;
        transition: transform 0.15s ease, box-shadow 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(56, 189, 248, 0.35) !important;
    }

    /* Verdict Card with Entrance Animation */
    .verdict-card {
        padding: 18px 24px;
        border-radius: 10px;
        margin: 1.2rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        animation: slideInUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
    }
    .verdict-left {
        flex: 1;
    }
    .verdict-true {
        background-color: rgba(34, 197, 94, 0.12);
        border: 1px solid #22c55e;
        color: #4ade80;
    }
    .verdict-false {
        background-color: rgba(239, 68, 68, 0.12);
        border: 1px solid #ef4444;
        color: #f87171;
    }
    .verdict-misleading {
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid #f59e0b;
        color: #fbbf24;
    }
    .verdict-badge {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .verdict-desc {
        font-size: 0.88rem;
        line-height: 1.45;
        opacity: 0.95;
    }
    .verdict-conf {
        font-size: 0.95rem;
        font-weight: 600;
        text-align: right;
        white-space: nowrap;
    }

    /* Evidence Items with Hover Transition */
    .evidence-item {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
        animation: slideInUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .evidence-item:hover {
        border-color: #38bdf8;
        transform: translateX(4px);
    }
    .evidence-text {
        font-size: 0.95rem;
        line-height: 1.55;
        color: #e2e8f0;
    }
    .evidence-meta {
        font-size: 0.78rem;
        color: #38bdf8;
        margin-top: 6px;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# 4. Pipeline Helpers
# ----------------------------------------------------------------------
def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.strip()
    t = URL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = REPEAT_PUNCT_RE.sub(r"\1", t)
    t = t.strip("\"'")
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    return unicodedata.normalize("NFC", t)


def detect_language(text: str):
    text_for_lid = text.replace("\n", " ").strip()
    if not text_for_lid:
        return None, 0.0
    try:
        top = detect_langs(text_for_lid)[0]
        return top.lang, float(top.prob)
    except Exception:
        return None, 0.0


def is_genuine_health_claim(text: str, lang: str) -> bool:
    text_low = text.lower()
    strong_list = STRONG_KEYWORDS.get(lang, []) + STRONG_KEYWORDS["en"]
    weak_list = WEAK_KEYWORDS.get(lang, []) + WEAK_KEYWORDS["en"]

    has_strong = any(kw.lower() in text_low for kw in strong_list)
    has_weak = any(kw.lower() in text_low for kw in weak_list)
    has_exclude = any(kw.lower() in text_low for kw in EXCLUDE_KEYWORDS)

    return (has_strong or has_weak) and not (has_exclude and not has_strong)


class SimpleVectorIndex:
    """NumPy cosine-similarity search for evidence retrieval."""

    def __init__(self, embeddings: np.ndarray):
        self.embeddings = embeddings.astype(np.float32)

    def search(self, query_embeddings: np.ndarray, k: int):
        sims = query_embeddings.astype(np.float32) @ self.embeddings.T
        k = min(k, self.embeddings.shape[0])
        idx = np.argsort(-sims, axis=1)[:, :k]
        scores = np.take_along_axis(sims, idx, axis=1)
        return scores, idx


# In-memory translation cache (avoids repeated requests during a session)
_TRANSLATION_CACHE = {}


def translate_text(text: str, target_lang: str, source_lang: str = "en") -> str:
    """Dynamically translates English evidence into user's selected language."""
    if not text or not isinstance(text, str):
        return ""
    if target_lang == source_lang or target_lang == "en":
        return text

    try:
        sentences = re.split(r"(?<=[.!?\n])\s+", text.strip())
        chunks, cur_chunk, cur_len = [], [], 0
        for s in sentences:
            if not s:
                continue
            if cur_len + len(s) > 1200 and cur_chunk:
                chunks.append(" ".join(cur_chunk))
                cur_chunk = [s]
                cur_len = len(s)
            else:
                cur_chunk.append(s)
                cur_len += len(s)
        if cur_chunk:
            chunks.append(" ".join(cur_chunk))

        translated_parts = []
        for chunk in chunks:
            url = (
                f"https://translate.googleapis.com/translate_a/single?client=gtx"
                f"&sl={source_lang}&tl={target_lang}&dt=t&q="
                + urllib.parse.quote(chunk)
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                trans_piece = "".join([part[0] for part in data[0] if part and part[0]])
                translated_parts.append(trans_piece if trans_piece else chunk)

        return " ".join(translated_parts)
    except Exception:
        return text


def get_translated_evidence(text: str, target_lang: str) -> str:
    if not text or target_lang in ("en", ""):
        return text
    cache_key = (text, target_lang)
    if cache_key in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[cache_key]
    translated = translate_text(text, target_lang=target_lang, source_lang="en")
    _TRANSLATION_CACHE[cache_key] = translated
    return translated


def _resolve_model_dir(base_dir: str, zip_path: str) -> str:
    if not os.path.exists(base_dir) and os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(base_dir)

    if os.path.exists(os.path.join(base_dir, "config.json")):
        return base_dir

    if os.path.exists(base_dir):
        for root, _, files in os.walk(base_dir):
            if "config.json" in files:
                return root
    return base_dir


def _normalize_label(raw_label: str) -> str:
    lbl = str(raw_label).strip().lower()
    if lbl in ("0", "true", "label_0", "supports"):
        return "True"
    if lbl in ("1", "false", "label_1", "refutes"):
        return "False"
    if lbl in ("2", "misleading", "label_2", "nei"):
        return "Misleading"
    return str(raw_label).title()


# ----------------------------------------------------------------------
# 5. Resource Loading (Cached)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models and medical evidence database...")
def load_resources():
    if not os.path.exists(EVIDENCE_CSV):
        return None, f"Missing required file: {EVIDENCE_CSV}. Place it next to app.py."

    if not os.path.exists(MODEL_DIR) and not os.path.exists(MODEL_ZIP):
        return None, f"Missing model: neither '{MODEL_DIR}' nor '{MODEL_ZIP}' was found."

    evidence_df = pd.read_csv(EVIDENCE_CSV, encoding="utf-8-sig")

    try:
        embed_model = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
    except Exception:
        embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    if os.path.exists(EMBEDDINGS_FILE):
        evidence_embeddings = np.load(EMBEDDINGS_FILE)
    else:
        evidence_embeddings = embed_model.encode(
            evidence_df["evidence"].astype(str).tolist(),
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        np.save(EMBEDDINGS_FILE, evidence_embeddings)

    index = SimpleVectorIndex(evidence_embeddings)

    resolved_model_path = _resolve_model_dir(MODEL_DIR, MODEL_ZIP)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(resolved_model_path)
    model = AutoModelForSequenceClassification.from_pretrained(resolved_model_path).to(device)
    model.eval()

    raw_id2label = getattr(model.config, "id2label", {0: "True", 1: "False", 2: "Misleading"})
    clean_id2label = {int(k): _normalize_label(v) for k, v in raw_id2label.items()}

    resources = {
        "evidence_df": evidence_df,
        "embed_model": embed_model,
        "index": index,
        "tokenizer": tokenizer,
        "model": model,
        "device": device,
        "id2label": clean_id2label,
    }
    return resources, None


# ----------------------------------------------------------------------
# 6. Inference Pipeline
# ----------------------------------------------------------------------
def run_pipeline(
    raw_claim: str,
    resources: dict,
    selected_language: str = "auto",
    translate_evidence: bool = True,
):
    result = {"input": raw_claim}

    # Language determination
    if selected_language and selected_language.lower() != "auto":
        lang = selected_language.lower()
        lang_conf = 1.0
        result["detected_language"] = lang
        result["language_confidence"] = lang_conf
        result["language_source"] = "user_selected"
    else:
        lang, lang_conf = detect_language(raw_claim)
        result["detected_language"] = lang
        result["language_confidence"] = lang_conf
        result["language_source"] = "auto_detected"

    if lang is None or lang not in SUPPORTED_LANGUAGES or lang_conf < MIN_LANG_CONFIDENCE:
        result["status"] = "unsupported_language"
        return result

    cleaned = basic_clean(raw_claim)
    result["cleaned_text"] = cleaned

    if not is_genuine_health_claim(cleaned, lang):
        result["status"] = "not_health_related"
        return result

    embed_model = resources["embed_model"]
    index = resources["index"]
    evidence_df = resources["evidence_df"]
    tokenizer = resources["tokenizer"]
    model = resources["model"]
    device = resources["device"]
    id2label = resources["id2label"]

    # Semantic Evidence Retrieval
    claim_emb = embed_model.encode([cleaned], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(claim_emb, TOP_K_EVIDENCE)
    top_evidence = [str(evidence_df.iloc[int(i)]["evidence"]) for i in indices[0]]
    top_scores = [float(s) for s in scores[0]]

    result["retrieved_evidence"] = top_evidence
    result["evidence_scores"] = top_scores

    # Translate evidence into user's selected language
    if translate_evidence and lang != "en":
        result["translated_evidence"] = [get_translated_evidence(ev, lang) for ev in top_evidence]
    else:
        result["translated_evidence"] = list(top_evidence)

    # Classification via mBERT (using English evidence as trained)
    classifier_input = cleaned + " [SEP] " + " ".join(top_evidence)
    inputs = tokenizer(
        classifier_input,
        truncation=True,
        max_length=256,
        padding="max_length",
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred_id = int(np.argmax(probs))

    result["status"] = "classified"
    result["predicted_label"] = id2label.get(pred_id, str(pred_id))
    result["confidence"] = float(probs[pred_id])
    result["all_label_probs"] = {id2label.get(i, str(i)): float(p) for i, p in enumerate(probs)}
    return result


# ----------------------------------------------------------------------
# 7. Main Dashboard Interface
# ----------------------------------------------------------------------
resources, load_error = load_resources()

if load_error:
    st.error(load_error)
    st.stop()

# Header
st.markdown(
    """
    <div class="header-box">
        <div class="main-title">
            <span class="title-icon">🩺</span>
            <span class="title-text">Fact-Checking System</span>
        </div>
        <div class="sub-title">
            Cross-Lingual Health Misinformation Detection in Indian Regional Languages<br>
            Using Medical Evidence Retrieval
        </div>
        <div class="accent-line"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Example Claims
example_claims = {
    "-- Choose an example claim --": ("", "auto"),
    "English: Hot water with turmeric cures COVID-19 completely": (
        "Drinking hot water with turmeric cures COVID-19 completely.",
        "en",
    ),
    "Hindi: गर्म पानी और हल्दी पीने से कोरोना पूरी तरह ठीक हो जाता है": (
        "गर्म पानी और हल्दी पीने से कोरोना पूरी तरह ठीक हो जाता है.",
        "hi",
    ),
    "Marathi: गरम पाणी आणि हळद प्यायल्याने कोरोना पूर्णपणे बरा होतो": (
        "गरम पाणी आणि हळद प्यायल्याने कोरोना पूर्णपणे बरा होतो.",
        "mr",
    ),
    "Bengali: গরম পানি এবং হলুদ পান করলে করোনা সম্পূর্ণ সেরে যায়": (
        "গরম পানি এবং হলুদ পান করলে করোনা সম্পূর্ণ সেরে যায়.",
        "bn",
    ),
    "Gujarati: ગરમ પાણી અને હળદર પીવાથી કોરોના સંપૂર્ણપણે મટે છે": (
        "ગરમ પાણી અને હળદર પીવાથી કોરોના સંપૂર્ણપણે મટે છે.",
        "gu",
    ),
    "English (Factual): COVID-19 vaccines prevent severe hospitalization": (
        "COVID-19 vaccines are effective at protecting people from getting seriously ill and hospitalized.",
        "en",
    ),
}

# Input Controls (Symmetrical 50/50 alignment)
col_ex, col_lang = st.columns([1, 1], gap="medium")

with col_ex:
    chosen_example = st.selectbox(
        "Try an example:",
        options=list(example_claims.keys()),
        index=0,
    )
    default_text, example_lang = example_claims[chosen_example]

with col_lang:
    lang_options = {
        "🌐 Auto-detect": "auto",
        "English": "en",
        "Hindi (हिंदी)": "hi",
        "Marathi (मराठी)": "mr",
        "Bengali (বাংলা)": "bn",
        "Gujarati (ગુજરાતી)": "gu",
    }
    lang_labels = list(lang_options.keys())
    # Match default if chosen from examples
    default_lang_idx = 0
    if example_lang != "auto":
        for i, (k, v) in enumerate(lang_options.items()):
            if v == example_lang:
                default_lang_idx = i
                break

    selected_lang_label = st.selectbox(
        "Claim language:",
        options=lang_labels,
        index=default_lang_idx,
    )
    selected_lang_code = lang_options[selected_lang_label]

claim_text = st.text_area(
    "Health claim to check:",
    value=default_text,
    height=110,
    placeholder="Paste any viral WhatsApp message, social media forward, or health advice",
)

check_btn = st.button("Check Claim", type="primary", use_container_width=True)

# ----------------------------------------------------------------------
# 8. Results Display
# ----------------------------------------------------------------------
if check_btn and claim_text.strip():
    with st.spinner("Analyzing claim and searching medical evidence..."):
        result = run_pipeline(
            claim_text.strip(),
            resources,
            selected_language=selected_lang_code,
            translate_evidence=True,
        )

    st.markdown("---")

    if result["status"] == "unsupported_language":
        st.warning(
            f"Language not confidently supported "
            f"(detected: `{result['detected_language']}`, confidence: `{result['language_confidence']:.2f}`).  \n"
            f"Please select your language explicitly from the **Claim language** dropdown above."
        )

    elif result["status"] == "not_health_related":
        lang_display = LANG_NAMES.get(result["detected_language"], result["detected_language"])
        st.info(
            f"**Detected language:** {lang_display}.  \n"
            f"This does not appear to be a health-related claim, so no verdict was generated."
        )

    elif result["status"] == "classified":
        lang_code = result["detected_language"]
        lang_display = LANG_NAMES.get(lang_code, lang_code)
        label = result["predicted_label"]
        conf = result["confidence"] * 100

        # Meaningful Verdict Explanations
        if label == "True":
            v_class, v_icon = "verdict-true", "✅"
            v_desc = "This claim is medically accurate and consistent with established scientific research."
        elif label == "False":
            v_class, v_icon = "verdict-false", "❌"
            v_desc = "This claim is medically incorrect and refuted by verified scientific medical evidence."
        else:
            v_class, v_icon = "verdict-misleading", "⚠️"
            v_desc = "This claim exaggerates health benefits, cherry-picks facts, or takes medical information out of context."

        st.markdown(
            f"""
            <div class="verdict-card {v_class}">
                <div class="verdict-left">
                    <div class="verdict-badge">{v_icon} VERDICT: {label.upper()}</div>
                    <div class="verdict-desc">{v_desc}</div>
                </div>
                <div class="verdict-conf">
                    {conf:.1f}% confidence<br>
                    <span style="font-size: 0.82rem; opacity: 0.85;">{lang_display}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Confidence Breakdown
        st.markdown("**Confidence breakdown:**")
        for lbl, prob in sorted(result["all_label_probs"].items(), key=lambda x: -x[1]):
            st.progress(prob, text=f"{lbl}: {prob * 100:.1f}%")

        # Authoritative Medical Evidence in Selected Language
        if lang_code != "en":
            st.markdown(f"**🩺 What Authoritative Medical Sources (WHO & Public Health) State (in {lang_display}):**")
        else:
            st.markdown("**🩺 What Authoritative Medical Sources (WHO & Public Health) State:**")

        for idx, (trans_ev, sc) in enumerate(
            zip(result["translated_evidence"], result["evidence_scores"]),
            start=1,
        ):
            st.markdown(
                f"""
                <div class="evidence-item">
                    <div class="evidence-text"><b>[{idx}]</b> {trans_ev}</div>
                    <div class="evidence-meta">Relevance similarity: {sc:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "🛡️ **Public Health Advisory:** Viral health messages can be misleading or dangerous. "
            "Never start, stop, or change any medical treatment without consulting a licensed doctor or certified healthcare specialist."
        )

elif check_btn:
    st.warning("Please enter a health claim first.")

# ----------------------------------------------------------------------
# 9. Clean Architecture & Evaluation Section
# ----------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("ℹ️ About the Project & Benchmark Results"):
    st.markdown(
        """
        **How it works:**
        1. **Intake & Language Filtering:** Evaluates claims across English, Hindi, Marathi, Bengali, and Gujarati.
        2. **Evidence Retrieval:** Uses `paraphrase-multilingual-mpnet-base-v2` to query a medical corpus of 12,021 fact passages (WHO Mythbusters + PUBHEALTH).
        3. **Veracity Classification:** A fine-tuned multilingual BERT (`mBERT`) model analyzes the claim alongside retrieved evidence to predict **True**, **False**, or **Misleading**.
        4. **Local Presentation:** Retrieved evidence is dynamically translated into the selected Indian regional language.
        """
    )

    st.markdown("**Empirical Benchmark (Macro-F1 Gain via Evidence Augmentation):**")
    bench_data = {
        "Language": ["Bengali (bn)", "Marathi (mr)", "Gujarati (gu)", "Hindi (hi)", "Overall"],
        "Claim Only (Baseline)": ["0.5118", "0.3885", "0.5496", "0.4760", "0.5273"],
        "With Evidence Retrieval": ["0.6341", "0.4399", "0.5762", "0.4791", "0.5620"],
        "Improvement": ["+12.2%", "+5.1%", "+2.7%", "+0.3%", "+3.5%"],
    }
    st.dataframe(pd.DataFrame(bench_data), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# 10. Sidebar Information
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩺 Fact-Checking System")
    st.caption("Evidence-Grounded Multilingual NLP")
    st.markdown("---")
    st.markdown(
        "**Core Technologies:**\n"
        "- **Classifier:** mBERT (`bert-base-multilingual-cased`)\n"
        "- **Bi-Encoder:** Multilingual MPNet (`768-d`)\n"
        "- **Evidence Corpus:** 12,021 WHO & PUBHEALTH Facts\n"
        "- **Languages:** English, Hindi, Marathi, Bengali, Gujarati"
    )
    st.markdown("---")
    st.caption(
        "This tool is an academic research project and not a substitute for professional medical consultation."
    )
