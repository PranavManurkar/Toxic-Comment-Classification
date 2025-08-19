# run from project root
import tensorflow as tf
m = tf.keras.models.load_model("models/best.h5", compile=False)
for i, layer in enumerate(m.layers):
    print(i, layer.name, type(layer))
    if isinstance(layer, tf.keras.layers.Embedding):
        print("  -> embedding input_dim:", layer.input_dim, "output_dim:", layer.output_dim)

