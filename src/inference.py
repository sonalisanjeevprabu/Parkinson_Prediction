import tensorflow as tf
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
import io

MODEL_PATH = "models/final_effnet_parkinson.keras"
IMG_SIZE = (224, 224)

app = Flask(__name__)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

def preprocess(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE)
    x = np.array(img).astype("float32")
    x = np.expand_dims(x, axis=0)
    return x

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img_bytes = request.files["image"].read()
    x = preprocess(img_bytes)
    prob = float(model.predict(x)[0][0])

    label = "Parkinson" if prob >= 0.5 else "Healthy"
    return jsonify({"label": label, "probability": prob})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
