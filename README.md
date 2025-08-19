# Toxic Comment Classification (Kaggle Competition)

This project is based on the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge).  
The task is a **multi-label classification problem**, where each comment can belong to one or more of the following categories:

- toxic  
- severe toxic  
- obscene  
- threat  
- insult  
- identity hate  

---

## 📊 Results

- **Best Public Score**: `0.75159` (AUC)  
- **Private Score**: `0.73439` (AUC)  
- Model: **Bi-directional LSTM with custom data generator** for efficient memory handling.

<img width="1594" height="440" alt="Screenshot 2025-08-19 191010" src="https://github.com/user-attachments/assets/f7791ea6-caaf-4435-8814-d5874f8b2608" />


---

## ⚙️ Approach

- Preprocessed raw text (lowercasing, punctuation handling, stopword filtering).  
- Tokenized comments and used **word embeddings** for feature representation.  
- Designed a **Bi-directional LSTM** network for sequence modeling.  
- Implemented a **custom Keras data generator** to load batches efficiently, enabling training on large datasets without memory issues.  
- Trained using **binary cross-entropy loss** for multi-label classification.

---

## 🚀 Key Features

- End-to-end reproducible training and inference pipeline.  
- Handles large text datasets using memory-efficient batch loading.  
- Achieves competitive Kaggle leaderboard scores.  

---

## 🛠️ Tech Stack

- Python, Pandas, NumPy  
- TensorFlow / Keras  
- Scikit-learn  
- Kaggle API for submission  

---

## 📌 Next Steps

- Experiment with transformer-based models (BERT, DistilBERT).  
- Hyperparameter tuning for deeper architectures.  
- Ensemble multiple models for better leaderboard performance.  
