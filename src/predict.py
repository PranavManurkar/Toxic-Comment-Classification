# src/predict.py
import argparse
import pandas as pd
import numpy as np
import pickle
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

TARGETS = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']

def load_model_any(path):
    # Load .keras, SavedModel dir, or .h5
    try:
        return tf.keras.models.load_model(path)
    except Exception as e:
        # Try legacy HDF5 load
        print("Default load failed, trying HDF5 load...:", e)
        return tf.keras.models.load_model(path, compile=False)

def prepare_texts(texts, tokenizer, maxlen):
    seqs = tokenizer.texts_to_sequences(texts)
    seqs = pad_sequences(seqs, maxlen=maxlen)
    return seqs

def find_embedding_vocab_size(model):
    # Look for Embedding layer (top-level or nested)
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Embedding):
            return layer.input_dim
    # Search nested layers (for nested models or wrappers)
    for layer in model.layers:
        sublayers = getattr(layer, "layers", None)
        if sublayers:
            for sub in sublayers:
                if isinstance(sub, tf.keras.layers.Embedding):
                    return sub.input_dim
    return None

def main(args):
    # Load model
    model = load_model_any(args.model)

    # Load tokenizer
    with open(args.tokenizer, "rb") as f:
        tokenizer = pickle.load(f)

    # Read input CSV (expects columns: id, comment_text OR comment_text only)
    df = pd.read_csv(args.input)
    if 'comment_text' not in df.columns:
        # try to detect other common column names
        raise ValueError("Input CSV must contain 'comment_text' column")

    texts = df['comment_text'].astype(str).tolist()
    X = prepare_texts(texts, tokenizer, args.maxlen)

    # Ensure integer dtype
    X = np.asarray(X, dtype=np.int32)

    # Find model embedding vocab size (input_dim)
    vocab_size = find_embedding_vocab_size(model)
    if vocab_size is None:
        print("Warning: no Embedding layer found in model; skipping index-clamp step.")
    else:
        # Determine OOV index from tokenizer, fallback to 1 then 0
        oov_idx = None
        try:
            if getattr(tokenizer, "oov_token", None):
                oov_idx = tokenizer.word_index.get(tokenizer.oov_token)
        except Exception:
            oov_idx = None

        if oov_idx is None:
            # common Keras defaults: 1 = oov, 0 = padding
            oov_idx = 1
        if oov_idx >= vocab_size:
            # if even the oov index is outside embedding range, fall back to padding index 0
            oov_idx = 0

        mask = X >= vocab_size
        if mask.any():
            cnt = int(mask.sum())
            X[mask] = oov_idx
            print(f"Clamped {cnt} out-of-range token indices to {oov_idx} (vocab_size={vocab_size})")

    # Predict (sigmoid outputs for multi-label)
    preds = model.predict(X, batch_size=args.batch_size, verbose=1)
    # preds shape: (n, 6)
    if preds.shape[1] != len(TARGETS):
        print(f"Warning: model output shape {preds.shape} but expected {len(TARGETS)} targets.")

    # Save raw probabilities to CSV
    probs_df = pd.DataFrame(preds, columns=TARGETS)
    out_df = pd.concat([df[['id']].reset_index(drop=True), probs_df.reset_index(drop=True)], axis=1) \
             if 'id' in df.columns else probs_df

    # Optionally produce binary columns using threshold
    if args.threshold is not None:
        bin_df = (probs_df >= args.threshold).astype(int)
        out_df = pd.concat([df[['id']].reset_index(drop=True), probs_df.reset_index(drop=True), bin_df.add_suffix('_bin')], axis=1) \
                 if 'id' in df.columns else pd.concat([probs_df, bin_df.add_suffix('_bin')], axis=1)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    # If Kaggle competition format: include id and 6 target probs
    if args.kaggle_format:
        # sample_submission has columns id and targets — follow that format
        if 'id' not in df.columns:
            raise ValueError("Kaggle format requires an 'id' column in input CSV (test.csv).")
        kaggle_out = pd.concat([df['id'].reset_index(drop=True), probs_df.reset_index(drop=True)], axis=1)
        kaggle_out.to_csv(args.output, index=False)
    else:
        out_df.to_csv(args.output, index=False)

    print("Saved predictions to", args.output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to saved model (.keras, folder or .h5)")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer pickle (models/tokenizer.pkl)")
    parser.add_argument("--input", default="data/raw/test.csv", help="Input CSV with 'comment_text' and optionally 'id'")
    parser.add_argument("--output", default="submission.csv", help="Output CSV path")
    parser.add_argument("--maxlen", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold to save binary preds")
    parser.add_argument("--kaggle-format", action="store_true", help="Save output in Kaggle submission format: id + 6 prob columns")
    args = parser.parse_args()
    main(args)
