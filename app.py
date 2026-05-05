from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

_model = None


def get_model():
    """Lazy-load the model on first request to avoid crash at startup."""
    global _model
    if _model is None:
        _model = joblib.load("models/model.pkl")
    return _model


@app.route("/")
def home():
    return "ML API Running"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    values = np.array([data["features"]])
    pred = get_model().predict(values)
    return jsonify({"prediction": int(pred[0])})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
