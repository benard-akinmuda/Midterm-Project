import lasio
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import pickle
import os

# ======================================================
# LOAD LAS FILE
# ======================================================
las_path = "data/HARK 11.las"
las = lasio.read(las_path)

# Convert LAS to dataframe
df = las.df()
df = df.reset_index()   # depth becomes a column

# ======================================================
# SELECT FEATURES & TARGET
# Modify according to the logs available in your LAS file
# ======================================================
features = ["GR", "DT", "RHOB", "NPHI", "ILD"]
target = "PHI"   # <-- this must be your porosity log name

# Check if columns exist
for col in features + [target]:
    if col not in df.columns:
        raise ValueError(f"ERROR: Column '{col}' not found in LAS file!")

X = df[features]
y = df[target]

# Drop NaNs
X = X.fillna(method="ffill").fillna(method="bfill")
y = y.fillna(method="ffill").fillna(method="bfill")

# ======================================================
# TRAIN/TEST SPLIT
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================================================
# SCALE FEATURES
# ======================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================================================
# TRAIN MODEL
# ======================================================
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# ======================================================
# SAVE MODEL + SCALER
# ======================================================
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Training complete!")
print("Saved model.pkl and scaler.pkl in /model folder")
