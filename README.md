# HealthGuard NLP

HealthGuard is a Streamlit app for exploring health claims in English, Hindi, Marathi, Bengali, and Gujarati. It retrieves relevant passages from a medical evidence corpus with multilingual MPNet, then uses a fine-tuned multilingual BERT (mBERT) model to classify the claim as True, False, or Misleading. The app displays the model verdict and the retrieved passages for review.

## Run locally

Install Python, Git, and Git LFS. Use a GitHub account with access to this repository.

```sh
git lfs install
git clone https://github.com/Ajayteli5252/healthguard-nlp.git
cd healthguard-nlp
git lfs pull
python -m venv .venv
```

Activate the virtual environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh. Then run these commands from the repository root.

```sh
python -m pip install streamlit torch transformers sentence-transformers langdetect numpy pandas
python -m streamlit run app.py
```

Git LFS downloads the mBERT checkpoint. The first app run also needs internet access to download the multilingual MPNet model if it is absent from your local cache.

Open the local URL printed by Streamlit, enter a health claim, and click **Check Claim**. Choose a language manually if automatic detection has trouble with a short claim.

## Project files

| Path | Contents |
| --- | --- |
| [`app.py`](app.py) | Streamlit interface, language detection, evidence retrieval, and classification |
| [`mbert_evidence_final/`](mbert_evidence_final/) | Fine-tuned model and tokenizer |
| [`evidence_corpus.csv`](evidence_corpus.csv) and [`evidence_embeddings.npy`](evidence_embeddings.npy) | Evidence passages and precomputed embeddings |
| [`PUBHEALTH/`](PUBHEALTH/) | PUBHEALTH dataset splits |
| [`training_pipeline/`](training_pipeline/) | Training data, notebooks, scripts, and evaluation results |

## Train and evaluate

The training pipeline compares claim-only and evidence-augmented models using mBERT or MuRIL. It reports accuracy and macro-F1 overall and by language. See the [training pipeline guide](training_pipeline/README.md) for notebook and command-line workflows and the [comparison results](training_pipeline/results/) for the recorded metrics.
