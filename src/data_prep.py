# src/data_prep.py
import argparse
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split

TARGETS = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']

def clean_text(s):
    if pd.isna(s):
        return ""
    return s.strip()

def main(input_csv, out_pkl):
    df = pd.read_csv(input_csv)
    df['comment_text'] = df['comment_text'].apply(clean_text)
    df[TARGETS] = df[TARGETS].fillna(0).astype(int)
    train, val = train_test_split(df, test_size=0.1, random_state=42,
                                  stratify=(df[TARGETS].sum(axis=1)>0))
    with open(out_pkl, "wb") as f:
        pickle.dump({"train": train, "val": val}, f)
    print("Saved processed data to", out_pkl)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--out-pkl", default="data/processed/train_val.pkl")
    args = parser.parse_args()
    main(args.input_csv, args.out_pkl)
