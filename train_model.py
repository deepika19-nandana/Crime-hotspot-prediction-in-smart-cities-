# train_model.py
import pandas as pd
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

geolocator = Nominatim(user_agent="zone_risk_app_train")
geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1, max_retries=2, error_wait_seconds=2.0)

def ensure_latlng(df):
    if 'lat' not in df.columns:
        df['lat'] = None
    if 'lng' not in df.columns:
        df['lng'] = None

    missing = df[df['lat'].isnull() | df['lng'].isnull()]
    for idx, row in missing.iterrows():
        area = row['area']
        try:
            loc = geocode(area)
            if loc:
                df.at[idx, 'lat'] = float(loc.latitude)
                df.at[idx, 'lng'] = float(loc.longitude)
            else:
                df.at[idx, 'lat'] = 12.9716
                df.at[idx, 'lng'] = 77.5946
        except Exception:
            df.at[idx, 'lat'] = 12.9716
            df.at[idx, 'lng'] = 77.5946
    return df

def get_time_block(hour):
    # Blocks: Midnight(0-4), Morning(5-11), Afternoon(12-16), Evening(17-20), Night(21-23)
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

def train_model():
    # Load base dataset
    df = pd.read_csv("crime_data.csv")

    # Append user data if exists
    if os.path.exists("user_data.csv"):
        df_user = pd.read_csv("user_data.csv")
        df = pd.concat([df, df_user], ignore_index=True)

    # Drop bad rows
    df = df.dropna(subset=["area", "time", "crime_type"]).copy()

    # Ensure lat/lng present (geocode missing)
    df = ensure_latlng(df)

    # Extract hour
    df['hour'] = df['time'].apply(lambda t: int(str(t).split(":")[0]) if pd.notna(t) and ":" in str(t) else 12)

    # Time block
    df['time_block'] = df['hour'].apply(get_time_block)

    # Weekday/month (use current date because dataset has no date field)
    now = datetime.now()
    df['weekday'] = now.weekday()
    df['month'] = now.month

    # Compute risk_level (historical counts per area+time_block)
    df['risk_level'] = 'Low'
    for (area, tblock), group in df.groupby(['area', 'time_block']):
        cnt = len(group)
        if cnt >= 5:
            df.loc[group.index, 'risk_level'] = 'High'
        elif cnt >= 2:
            df.loc[group.index, 'risk_level'] = 'Medium'

    # Encoders
    le_area = LabelEncoder()
    le_crime = LabelEncoder()
    le_timeblock = LabelEncoder()

    df['area_enc'] = le_area.fit_transform(df['area'])
    df['crime_enc'] = le_crime.fit_transform(df['crime_type'])
    df['tblock_enc'] = le_timeblock.fit_transform(df['time_block'])

    # Features: area_enc, crime_enc, tblock_enc, weekday, month, lat, lng
    X = df[['area_enc', 'crime_enc', 'tblock_enc', 'weekday', 'month', 'lat', 'lng']]
    y = df['risk_level']

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    # Save
    joblib.dump(model, "risk_model.pkl")
    joblib.dump(le_area, "le_area.pkl")
    joblib.dump(le_crime, "le_crime.pkl")
    joblib.dump(le_timeblock, "le_timeblock.pkl")

    print("Training complete. Model and encoders saved.")

if __name__ == "__main__":
    train_model()