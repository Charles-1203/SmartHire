
from pathlib import Path

import joblib
import torch
import torch.nn as nn


# ==========================================
# 1. DEFINE THE MODEL ARCHITECTURE
# ==========================================

class ResumeClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 2. DEFINE MODEL FILE PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "ml_models" / "resume_classifier.pth"
SCALER_PATH = PROJECT_ROOT / "ml_models" / "feature_scaler.joblib"


# ==========================================
# 3. LOAD MODEL AND SCALER
# ==========================================

def load_model_and_scaler():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

    model = ResumeClassifier()

    weights = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# ==========================================
# 4. PREDICT USING NEW INPUT
# ==========================================

def predict_resume(features):

    model, scaler = load_model_and_scaler()

    if len(features) != 4:
        raise ValueError("Exactly four numerical features are required.")

    scaled_features = scaler.transform([features])

    input_tensor = torch.tensor(
        scaled_features,
        dtype=torch.float32
    )

    with torch.no_grad():
        output = model(input_tensor)
        prediction = torch.argmax(output, dim=1)

    return int(prediction.item())
