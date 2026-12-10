import datetime
import os
from functools import wraps

import jwt

import joblib
import pandas as pd
import sklearn
from flask import Flask, jsonify, request

app = Flask(__name__)

# Load models
rings_model = joblib.load("models/abalone_model.joblib")
min10_model = joblib.load("models/abalone_gammal.joblib")

FEATURES = ["Sex", "Length", "Height", "Whole_weight", "Shucked_weight", "Shell_weight"]
VALID_SEX = {"M", "F", "I"}
MAX_BATCH = 100

SECRET_KEY = os.environ.get("SECRET_KEY", "mycket_hemligt")
TOKEN_HOURS = 1

# Users
USERS = {
	"jonas": "password",
	"teacher": "pass123",
}

# Validate data. Check if valid JSON and inputs
def validate(data):
	if not isinstance(data, dict):
		return "Must be JSON with content type application/json"

	missing = [f for f in FEATURES if f not in data]
	if missing:
		return f"Missing fields: {', '.join(missing)}"

	if data["Sex"] not in VALID_SEX:
		return "Sex must be M, F or I"

	for f in FEATURES[1:]:
		value = data[f]
		if isinstance(value, bool) or not isinstance(value, (int, float)):
			return f"{f} must be a number"
		if value <= 0:
			return f"{f} must be greater than 0"

	return None

# Predict rings and probability for a list of abalones
def make_predictions(abalones):
	df = pd.DataFrame(abalones, columns=FEATURES)
	rings = rings_model.predict(df)
	probabilities = min10_model.predict_proba(df)[:, 1]

	results = []
	for i in range(len(rings)):
		results.append({
			"rings": round(float(rings[i]), 1),
			"age": round(float(rings[i]) + 1.5, 1),
			"probability_min_10_rings": round(float(probabilities[i]), 2),
		})

	return results

# Token > endpoint
def require_token(f):
	@wraps(f)
	def wrapper(*args, **kwargs):
		header = request.headers.get("Authorization", "")
		if not header.startswith("Bearer "):
			return jsonify({"error": "Missing token <token>"}), 401

		token = header.removeprefix("Bearer ")
		try:
			jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
		except jwt.ExpiredSignatureError:
			return jsonify({"error": "Token expired"}), 401
		except jwt.InvalidTokenError:
			return jsonify({"error": "Invalid token"}), 401

		return f(*args, **kwargs)
	return wrapper


@app.post("/login")
def login():
	data = request.get_json(silent=True)
	if not isinstance(data, dict) or "username" not in data or "password" not in data:
		return jsonify({"error": "Send username and password as JSON"}), 400

	if USERS.get(data["username"]) != data["password"]:
		return jsonify({"error": "Wrong username or password"}), 401

	payload = {
		"sub": data["username"],
		"exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=TOKEN_HOURS),
	}
	token = jwt.encode(payload, SECRET_KEY, algorithm="HS256")
	return jsonify({"token": token, "expires_in_hours": TOKEN_HOURS})

# Check if server is running
@app.get("/health")
def health():
	return jsonify({"status": "alive and well!"})


# Info features and models
@app.get("/model-info")
def model_info():
	return jsonify(
		{
			"features": FEATURES,
			"valid_sex": sorted(VALID_SEX),
			"units": "Length and Height in mm, weights in gram",
			"rings_model": {
				"type": type(rings_model.named_steps["modell"]).__name__,
				"target": "Rings (age = rings + 1.5)",
				"test_mae": 1.45,
				"test_rmse": 2.09,
				"test_r2": 0.59,
			},
			"min10_model": {
				"type": type(min10_model.named_steps["modell"]).__name__,
				"target": "Probability of at least 10 rings",
				"test_accuracy": 0.80,
			},
			"scikit_learn_version": sklearn.__version__,
		}
	)


# Predict one abalone
@app.post("/predict")
@require_token
def predict():
	data = request.get_json(silent=True)

	error = validate(data)
	if error:
		return jsonify({"error": error}), 400

	return jsonify(make_predictions([data])[0])


# Predict list of abalones
@app.post("/predict/batch")
@require_token
def predict_batch():
	data = request.get_json(silent=True)

	if not isinstance(data, list) or len(data) == 0:
		return jsonify({"error": "Must be a non-empty JSON list of abalones"}), 400
	if len(data) > MAX_BATCH:
		return jsonify({"error": f"Max {MAX_BATCH} abalones per request"}), 400

	for i, abalone in enumerate(data):
		error = validate(abalone)
		if error:
			return jsonify({"error": f"Abalone {i}: {error}"}), 400

	return jsonify({"predictions": make_predictions(data)})


if __name__ == "__main__":
	app.run(debug=True)