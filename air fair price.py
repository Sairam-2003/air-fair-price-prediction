# airfare_predict.py
"""
Airfare price prediction example (sklearn RandomForest).
Assumes you have a CSV named 'airfare_data.csv' with columns similar to:
date_of_journey, dep_time, arrival_time, duration, airline, source, destination,
total_stops, additional_info, price
"""

import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# ---------- Helper functions ----------
def parse_duration_to_minutes(duration_str):
    """
    Convert duration strings like "2h 50m", "5h", "50m" to minutes (int).
    """
    if pd.isna(duration_str):
        return np.nan
    hours = 0
    minutes = 0
    h_match = re.search(r'(\d+)\s*h', duration_str)
    m_match = re.search(r'(\d+)\s*m', duration_str)
    if h_match:
        hours = int(h_match.group(1))
    if m_match:
        minutes = int(m_match.group(1))
    return hours * 60 + minutes

def parse_time_to_minutes(time_str):
    """
    Convert time like '22:20' to minutes since midnight (int).
    If time_str is missing/invalid, return np.nan.
    """
    try:
        parts = time_str.split(':')
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return np.nan

# ---------- Load data ----------
df = pd.read_csv('airfare_data.csv')

# Quick view (uncomment to inspect)
# print(df.head())

# ---------- Basic cleaning & feature engineering ----------
# Standardize column names (lowercase)
df.columns = [c.strip().lower() for c in df.columns]

# Expected names (adapt if your csv differs)
# date_of_journey, dep_time, arrival_time, duration, airline, source, destination, total_stops, additional_info, price

# Parse journey date to extract day/month/weekday
if 'date_of_journey' in df.columns:
    # support formats like '24/03/2019' or '2019-03-24'
    df['date_of_journey'] = pd.to_datetime(df['date_of_journey'], dayfirst=True, errors='coerce')
    df['journey_day'] = df['date_of_journey'].dt.day
    df['journey_month'] = df['date_of_journey'].dt.month
    df['journey_weekday'] = df['date_of_journey'].dt.weekday
else:
    # if missing, set NaNs (model can still train if other features present)
    df['journey_day'] = np.nan
    df['journey_month'] = np.nan
    df['journey_weekday'] = np.nan

# Departure / arrival times -> minutes since midnight
if 'dep_time' in df.columns:
    df['dep_minutes'] = df['dep_time'].apply(parse_time_to_minutes)
else:
    df['dep_minutes'] = np.nan

if 'arrival_time' in df.columns:
    df['arrival_minutes'] = df['arrival_time'].apply(parse_time_to_minutes)
else:
    df['arrival_minutes'] = np.nan

# Duration to minutes
if 'duration' in df.columns:
    df['duration_minutes'] = df['duration'].apply(parse_duration_to_minutes)
else:
    df['duration_minutes'] = np.nan

# total_stops: normalize to numeric stops (e.g., 'non-stop' or 'non stop' -> 0, '1 stop' -> 1)
def normalize_stops(x):
    if pd.isna(x):
        return np.nan
    x = str(x).lower().strip()
    if 'non' in x:
        return 0
    m = re.search(r'(\d+)', x)
    if m:
        return int(m.group(1))
    return np.nan

if 'total_stops' in df.columns:
    df['stops'] = df['total_stops'].apply(normalize_stops)
else:
    df['stops'] = np.nan

# Price as target
if 'price' not in df.columns:
    raise ValueError("Expected a 'price' column in airfare_data.csv")

# Select features for the model - adapt as needed
feature_cols = [
    'airline', 'source', 'destination', 'stops', 'journey_day', 'journey_month',
    'journey_weekday', 'dep_minutes', 'arrival_minutes', 'duration_minutes'
]

# Keep only these (plus target)
data = df[feature_cols + ['price']].copy()

# Simple imputation: numeric -> median; categorical -> fill 'missing'
num_cols = data.select_dtypes(include=[np.number]).columns.tolist()
# exclude 'price' from feature numeric list
num_cols = [c for c in num_cols if c != 'price']
cat_cols = [c for c in data.columns if c not in num_cols + ['price']]

# Build preprocessing + model pipeline
numeric_transformer = 'passthrough'  # we'll impute via SimpleImputer in pipeline instead of here
from sklearn.impute import SimpleImputer

preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
        ]), cat_cols)
    ],
    remainder='drop'  # drop any other columns
)

# Model pipeline
model = Pipeline(steps=[
    ('preproc', preprocessor),
    ('reg', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

# Prepare X, y
X = data[feature_cols]
y = data['price'].astype(float)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit model
print("Training model...")
model.fit(X_train, y_train)
print("Training finished.")

# ---------- Evaluate ----------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Evaluation on test set:")
print(f"  MAE  : {mae:.2f}")
print(f"  RMSE : {rmse:.2f}")
print(f"  R^2  : {r2:.3f}")

# Feature importance is a little more work because of one-hot encoding. We'll compute approximate importances:
# Get feature names after preprocessing
def get_feature_names(column_transformer):
    """
    Utility to get feature names from ColumnTransformer (works with our preprocessor).
    """
    output_features = []
    for name, trans, cols in column_transformer.transformers_:
        if name == 'remainder':
            continue
        if hasattr(trans, 'named_steps') and 'onehot' in trans.named_steps:
            # categorical pipeline
            ohe = trans.named_steps['onehot']
            input_cols = cols
            ohe_feature_names = ohe.get_feature_names_out(input_cols)
            output_features.extend(list(ohe_feature_names))
        else:
            # numeric or passthrough
            output_features.extend(cols)
    return output_features

try:
    feature_names = get_feature_names(model.named_steps['preproc'])
    importances = model.named_steps['reg'].feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(20)
    print("\nTop feature importances:")
    print(feat_imp)
except Exception:
    # Fallback if transformer objects differ by scikit-learn version
    print("Could not compute readable feature importances for this sklearn version.")

# ---------- Save model ----------
joblib.dump(model, 'airfare_price_model.pkl')
print("Saved trained model to 'airfare_price_model.pkl'.")

# ---------- Predict function example ----------
def predict_single(sample: dict):
    """
    sample e.g.
    {
      'airline': 'IndiGo',
      'source': 'Delhi',
      'destination': 'Cochin',
      'stops': 1,
      'journey_day': 24,
      'journey_month': 3,
      'journey_weekday': 6,
      'dep_minutes': 540,
      'arrival_minutes': 820,
      'duration_minutes': 280
    }
    """
    sample_df = pd.DataFrame([sample])
    # Ensure all expected feature columns exist in the same order
    sample_df = sample_df[feature_cols]
    model_loaded = joblib.load('airfare_price_model.pkl')
    pred = model_loaded.predict(sample_df)[0]
    return pred

# Example usage:
# sample = {
#   'airline': 'IndiGo', 'source': 'Delhi', 'destination': 'Cochin', 'stops': 1,
#   'journey_day': 24, 'journey_month': 3, 'journey_weekday': 6,
#   'dep_minutes': 540, 'arrival_minutes': 820, 'duration_minutes': 280
# }
# print("Predicted price:", predict_single(sample))