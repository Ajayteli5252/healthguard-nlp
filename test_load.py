import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import time
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_csv("evidence_corpus.csv", encoding="utf-8-sig")
embed_model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

print("Encoding 100 rows to test speed...")
t0 = time.time()
embed_model.encode(df["evidence"].tolist()[:100], batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
elapsed = time.time() - t0
print(f"Encoded 100 rows in {elapsed:.2f}s")
print(f"Estimated time for 12021 rows: {(elapsed/100)*12021 / 60:.2f} minutes")
