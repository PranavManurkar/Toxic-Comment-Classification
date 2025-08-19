# src/make_tokenizer.py
import pandas as pd
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from pathlib import Path
import sys

train_csv = Path("data/raw/train.csv")
out_tokenizer = Path("models/tokenizer.pkl")
out_tokenizer.parent.mkdir(parents=True, exist_ok=True)

if not train_csv.exists():
    print(f"ERROR: {train_csv} not found", file=sys.stderr)
    sys.exit(1)

df = pd.read_csv(train_csv)

# choose the right column safely
if "comment_text" in df.columns:
    texts_series = df["comment_text"]
elif "text" in df.columns:
    texts_series = df["text"]
else:
    # fallback to first column
    texts_series = df.iloc[:, 0]

texts = texts_series.fillna("").astype(str).tolist()

# IMPORTANT: set these to whatever you used in training!
tok = Tokenizer(num_words=50000, oov_token="<OOV>")
tok.fit_on_texts(texts)

with open(out_tokenizer, "wb") as f:
    pickle.dump(tok, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Saved tokenizer to", out_tokenizer)

