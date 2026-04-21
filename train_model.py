import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# =========================
# 1. DATA CONTOH (dummy dulu)
# =========================
X = np.random.rand(300, 11)

y = np.random.choice(["IT", "Business", "Engineer"], 300)

# =========================
# 2. SCALER
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 3. MODEL
# =========================
model = RandomForestClassifier()
model.fit(X_scaled, y)

# =========================
# 4. SAVE FILE PKL
# =========================
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✔ model.pkl & scaler.pkl berhasil dibuat")