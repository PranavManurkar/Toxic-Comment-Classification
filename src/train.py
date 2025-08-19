# src/train.py
import argparse
import pickle
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.model import build_model
from tensorflow.keras.callbacks import ModelCheckpoint

MAXLEN = 200
VOCAB = 20000

def prepare_sequences(texts, tokenizer=None):
    if tokenizer is None:
        tokenizer = Tokenizer(num_words=VOCAB)
        tokenizer.fit_on_texts(texts)
    seqs = tokenizer.texts_to_sequences(texts)
    seqs = pad_sequences(seqs, maxlen=MAXLEN)
    return seqs, tokenizer

def main(processed_pkl):
    with open(processed_pkl, "rb") as f:
        data = pickle.load(f)
    train = data["train"]
    val = data["val"]

    # example: use only comment_text and targets
    X_train_text = train['comment_text'].astype(str).tolist()
    y_train = train[['toxic','severe_toxic','obscene','threat','insult','identity_hate']].values

    X_val_text = val['comment_text'].astype(str).tolist()
    y_val = val[['toxic','severe_toxic','obscene','threat','insult','identity_hate']].values

    X_train, tokenizer = prepare_sequences(X_train_text)
    X_val, _ = prepare_sequences(X_val_text, tokenizer)

    model = build_model(VOCAB, embed_dim=100, maxlen=MAXLEN)
    ckpt = ModelCheckpoint("models/best.h5", save_best_only=True, monitor="val_loss")
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=3, batch_size=128, callbacks=[ckpt])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-pkl", default="data/processed/train_val.pkl")
    args = parser.parse_args()
    main(args.processed_pkl)
