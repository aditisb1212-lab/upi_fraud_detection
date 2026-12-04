"""Flask REST API for transaction fraud prediction."""
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
MODEL_FILE = Path("fraud_model.joblib")
bundle = None

def load_bundle():
    global bundle
    if bundle is None and MODEL_FILE.exists():
        bundle = joblib.load(MODEL_FILE)
    return bundle

@app.get("/")
def home():
    return jsonify({
        "message": "UPI Fraud Detection API is running",
        "endpoints": ["/health", "/predict"],
        "required_fields": ["amount", "location_match", "txn_hour", "txn_frequency"]
    })

@app.get("/health")
def health():
    loaded = load_bundle() is not None
    return jsonify({"status": "ok" if loaded else "model_not_found",
                    "model_loaded": loaded}), (200 if loaded else 503)

@app.post("/predict")
def predict():
    loaded = load_bundle()
    if loaded is None:
        return jsonify({"error": "Model not found. Run `python train_model.py` first."}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object in the request body."}), 400

    features = loaded["features"]
    missing = [name for name in features if name not in payload]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        row = {
            "amount": float(payload["amount"]),
            "location_match": int(payload["location_match"]),
            "txn_hour": int(payload["txn_hour"]),
            "txn_frequency": int(payload["txn_frequency"]),
        }
    except (TypeError, ValueError):
        return jsonify({"error": "Feature values must be valid numbers."}), 400

    if row["amount"] <= 0:
        return jsonify({"error": "amount must be greater than 0."}), 400
    if row["location_match"] not in (0, 1):
        return jsonify({"error": "location_match must be 1 (match) or 0 (mismatch)."}), 400
    if not 0 <= row["txn_hour"] <= 23:
        return jsonify({"error": "txn_hour must be between 0 and 23."}), 400
    if row["txn_frequency"] < 1:
        return jsonify({"error": "txn_frequency must be at least 1."}), 400

    X = pd.DataFrame([row], columns=features)
    probability = float(loaded["model"].predict_proba(X)[0, 1])
    threshold = float(loaded.get("threshold", 0.50))
    prediction = int(probability >= threshold)

    return jsonify({
        "prediction": "Fraudulent" if prediction else "Genuine",
        "is_fraud": prediction,
        "fraud_probability": round(probability, 4),
        "threshold": threshold,
        "message": "Flag for review" if prediction else "No fraud signal detected by this model"
    })

if __name__ == "__main__":
    if load_bundle() is None:
        raise SystemExit("Model missing. Run `python train_model.py` before starting Flask.")
    app.run(host="127.0.0.1", port=5000, debug=False)
