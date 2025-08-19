# src/model.py
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dense, GlobalMaxPool1D
from tensorflow.keras.models import Model

def build_model(vocab_size, embed_dim=100, maxlen=200):
    inp = Input(shape=(maxlen,), dtype="int32")
    x = Embedding(vocab_size, embed_dim, input_length=maxlen)(inp)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = GlobalMaxPool1D()(x)
    out = Dense(6, activation="sigmoid")(x)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return model
