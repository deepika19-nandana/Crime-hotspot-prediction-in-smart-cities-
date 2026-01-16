# app.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
import joblib
import train_model
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from datetime import datetime

app = Flask(__name__)

last_coords = {"lat": 12.9716, "lng": 77.5946}

geolocator = Nominatim(user_agent="zone_risk_app")
geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1, max_retries=2, error_wait_seconds=2.0)

def load_model():
    if os.path.exists("risk_model.pkl") and os.path.exists("le_area.pkl") and os.path.exists("le_crime.pkl") and os.path.exists("le_timeblock.pkl"):
        model = joblib.load("risk_model.pkl")
        le_area = joblib.load("le_area.pkl")
        le_crime = joblib.load("le_crime.pkl")
        le_timeblock = joblib.load("le_timeblock.pkl")
        return model, le_area, le_crime, le_timeblock
    return None, None, None, None

def get_time_block(hour):
    h = int(hour)
    if 0 <= h <= 4:
        return "Midnight"
    if 5 <= h <= 11:
        return "Morning"
    if 12 <= h <= 16:
        return "Afternoon"
    if 17 <= h <= 20:
        return "Evening"
    return "Night"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/add-data-page")
def add_data_page():
    return render_template("add_data.html")

@app.route("/nearby-police-page")
def nearby_police_page():
    return render_template("nearby_police.html")

@app.route("/last-coords")
def get_last_coords():
    return jsonify(last_coords)


        

    
@app.route("/predict", methods=["POST"])
def predict():
    global last_coords

    payload = request.get_json()
    if not payload or "area" not in payload or "time" not in payload:
        return jsonify({"error": "Invalid input"}), 400

    area = payload["area"]
    time = payload["time"]

    # Parse hour
    if ":" in time:
        hour = int(time.split(":")[0])
    else:
        hour = 12

    tblock = get_time_block(hour)

    # Load model & encoders
    model, le_area, le_crime, le_timeblock = load_model()
    if model is None:
        return jsonify({"error": "Model not trained"}), 500

    # Load dataset
    df = pd.read_csv("crime_data.csv")
    if os.path.exists("user_data.csv"):
        df_user = pd.read_csv("user_data.csv")
        df = pd.concat([df, df_user], ignore_index=True)

    df = df.dropna(subset=["area", "time", "crime_type"])

    # ============================================================
    # 1️⃣ GEOCODE SEARCHED AREA
    # ============================================================
    try:
        loc = geocode(area)
        if loc:
            lat = float(loc.latitude)
            lng = float(loc.longitude)
        else:
            lat = 12.9716
            lng = 77.5946
    except:
        lat = 12.9716
        lng = 77.5946

    last_coords["lat"] = lat
    last_coords["lng"] = lng

    # ============================================================
    # 2️⃣ FIND NEAREST STORED AREA (for unknown areas)
    # ============================================================
    df_known = df.dropna(subset=["lat", "lng"]).copy()

    def dist(r):
        return ((r['lat'] - lat)**2 + (r['lng'] - lng)**2) ** 0.5

    df_known["distance"] = df_known.apply(dist, axis=1)

    nearest_area = None
    nearest_crime = None

    if len(df_known) > 0:
        nearest_row = df_known.sort_values("distance").iloc[0]
        nearest_area = nearest_row["area"]
        nearest_crime = nearest_row["crime_type"]

    # ============================================================
    # 3️⃣ DECIDE AREA & CRIME TYPE (with fallback)
    # ============================================================
    area_known = area in le_area.classes_

    if area_known:
        final_area = area
        df_area = df[df['area'].str.contains(area, case=False, na=False)]
        crime_type = df_area['crime_type'].mode()[0] if len(df_area) > 0 else df['crime_type'].mode()[0]
    elif nearest_area:
        final_area = nearest_area
        crime_type = nearest_crime
    else:
        final_area = le_area.classes_[0]
        crime_type = df['crime_type'].mode()[0]

    # Encode
    try:
        area_enc = le_area.transform([final_area])[0]
    except:
        area_enc = 0

    try:
        crime_enc = le_crime.transform([crime_type])[0]
    except:
        crime_enc = 0

    try:
        tblock_enc = le_timeblock.transform([tblock])[0]
    except:
        tblock_enc = 0

    # ============================================================
    # 4️⃣ ML PREDICTION
    # ============================================================
    now = datetime.now()
    weekday = now.weekday()
    month = now.month

    X_pred = [[area_enc, crime_enc, tblock_enc, weekday, month, lat, lng]]
    ml_risk = model.predict(X_pred)[0]

    # ============================================================
    # 5️⃣ HOUR-BASED RISK ADJUSTMENT (Only for unknown areas!)
    # ============================================================
    final_risk = ml_risk  # default

    if not area_known:  # <--- ONLY IF AREA NOT IN DATASET
        if 0 <= hour <= 4:
            final_risk = "High"
        elif 21 <= hour <= 23:
            final_risk = "Medium"
        elif 17 <= hour <= 20:
            final_risk = "Medium"
        elif 5 <= hour <= 16:
            final_risk = "Low"

    return jsonify({
        "prediction": final_risk,
        "lat": lat,
        "lng": lng,
        "used_area": final_area,
        "fallback": "unknown_with_hour_logic" if not area_known else "exact-area"
    })


@app.route("/add-data", methods=["POST"])
def add_data():
    data = request.get_json()
    if not data or not all(k in data for k in ("area", "time", "crime_type")):
        return jsonify({"error": "Invalid input"}), 400

    # geocode and attach lat/lng
    try:
        loc = geocode(data['area'])
        data['lat'] = float(loc.latitude) if loc else 12.9716
        data['lng'] = float(loc.longitude) if loc else 77.5946
    except Exception:
        data['lat'] = 12.9716
        data['lng'] = 77.5946

    # append to user_data.csv
    new_row = pd.DataFrame([data])
    if os.path.exists("user_data.csv"):
        new_row.to_csv("user_data.csv", mode='a', header=False, index=False)
    else:
        new_row.to_csv("user_data.csv", index=False)

    # retrain model
    train_model.train_model()

    return jsonify({"success": True})

if __name__ == "__main__":
    # train on startup
    train_model.train_model()
    app.run(debug=True)