from urllib import request

import numpy as np
import joblib
from flask import Flask, request, jsonify


app = Flask(__name__)
model = joblib.load("trained_model.joblib")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array(data["features"]).reshape(1, -1)
        # Make prediction
        prediction = model.predict(features)

        # Return as JSON
        return jsonify({"prediction": prediction.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

