
import torch
import torch.nn as nn
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 1. Reproducibility
torch.manual_seed(42)


# 2. Create synthetic dataset
X = torch.tensor([
    [0.9, 0.8, 0.9, 0.8],
    [0.2, 0.3, 0.4, 0.2],
    [0.8, 0.9, 0.8, 0.9],
    [0.1, 0.2, 0.3, 0.1],
    [0.9, 0.9, 0.8, 0.7],
    [0.3, 0.2, 0.1, 0.2],
    [0.8, 0.7, 0.9, 0.8],
    [0.2, 0.1, 0.3, 0.2],
    [0.9, 0.8, 0.9, 0.9],
    [0.1, 0.3, 0.2, 0.1],
    [0.7, 0.8, 0.7, 0.8],
    [0.2, 0.2, 0.1, 0.3],
    [0.85, 0.9, 0.8, 0.9],
    [0.3, 0.4, 0.2, 0.1],
    [0.8, 0.8, 0.9, 0.7],
    [0.1, 0.2, 0.2, 0.3],
    [0.9, 0.9, 0.9, 0.8],
    [0.2, 0.3, 0.1, 0.2],
    [0.75, 0.8, 0.9, 0.8],
    [0.3, 0.2, 0.3, 0.1],
    [0.85, 0.85, 0.8, 0.9],
    [0.1, 0.1, 0.2, 0.2],
    [0.8, 0.9, 0.7, 0.8],
    [0.2, 0.2, 0.2, 0.1],
    [0.9, 0.8, 0.8, 0.9],
    [0.3, 0.3, 0.2, 0.2],
    [0.7, 0.9, 0.8, 0.7],
    [0.2, 0.1, 0.2, 0.3],
    [0.8, 0.8, 0.9, 0.9],
    [0.1, 0.2, 0.1, 0.2],
    [0.9, 0.9, 0.8, 0.8],
    [0.2, 0.3, 0.2, 0.1],
    [0.8, 0.7, 0.8, 0.9],
    [0.3, 0.1, 0.2, 0.2],
    [0.85, 0.8, 0.9, 0.8],
    [0.1, 0.2, 0.3, 0.2],
    [0.75, 0.85, 0.8, 0.9],
    [0.2, 0.2, 0.3, 0.1],
    [0.9, 0.8, 0.9, 0.7],
    [0.3, 0.2, 0.1, 0.2]
], dtype=torch.float32)


# 3. Create binary classification labels
y = torch.tensor([
    1, 0, 1, 0, 1, 0, 1, 0,
    1, 0, 1, 0, 1, 0, 1, 0,
    1, 0, 1, 0, 1, 0, 1, 0,
    1, 0, 1, 0, 1, 0, 1, 0,
    1, 0, 1, 0, 1, 0, 1, 0
], dtype=torch.long)


# 4. Split training and temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X.numpy(),
    y.numpy(),
    test_size=0.30,
    random_state=42,
    stratify=y.numpy()
)


# 5. Split temporary data into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# 6. Normalize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_val = scaler.transform(X_val)

X_test = scaler.transform(X_test)


# 7. Convert arrays into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# 8. Define neural network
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


model = ResumeClassifier()


# 9. Define loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# 10. Train the model
epochs = 100

for epoch in range(epochs):

    model.train()

    predictions = model(X_train)

    loss = criterion(predictions, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_predictions = model(X_val)

        val_loss = criterion(
            val_predictions,
            y_val
        )

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {loss.item():.4f} "
            f"Validation Loss: {val_loss.item():.4f}"
        )


# 11. Final evaluation on unseen test data
model.eval()

with torch.no_grad():

    test_outputs = model(X_test)

    predicted_classes = torch.argmax(
        test_outputs,
        dim=1
    )

    actual_classes = y_test


# 12. Calculate evaluation metrics
accuracy = accuracy_score(
    actual_classes.numpy(),
    predicted_classes.numpy()
)

precision = precision_score(
    actual_classes.numpy(),
    predicted_classes.numpy(),
    zero_division=0
)

recall = recall_score(
    actual_classes.numpy(),
    predicted_classes.numpy(),
    zero_division=0
)

f1 = f1_score(
    actual_classes.numpy(),
    predicted_classes.numpy(),
    zero_division=0
)


# 13. Display results
print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(
    actual_classes.numpy(),
    predicted_classes.numpy()
))

print("\nClassification Report:")
print(classification_report(
    actual_classes.numpy(),
    predicted_classes.numpy(),
    zero_division=0
))

print("\nDataset Sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# ==========================================
# STEP 5: SAVE THE TRAINED MODEL AND SCALER
# ==========================================

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Create the model storage directory
MODEL_DIR = PROJECT_ROOT / "ml_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Define file paths
MODEL_PATH = MODEL_DIR / "resume_classifier.pth"
SCALER_PATH = MODEL_DIR / "feature_scaler.joblib"

# Save trained model weights
torch.save(model.state_dict(), MODEL_PATH)

# Save the fitted StandardScaler
joblib.dump(scaler, SCALER_PATH)

print("\nModel and scaler saved successfully!")
print("Model path:", MODEL_PATH)
print("Scaler path:", SCALER_PATH)


# ==========================================
# STEP 6: LOAD THE SAVED MODEL AND SCALER
# ==========================================

# Create a new instance of the same neural network
loaded_model = ResumeClassifier()

# Load the saved model weights
saved_weights = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

loaded_model.load_state_dict(saved_weights)
loaded_model.eval()

# Load the saved scaler
loaded_scaler = joblib.load(SCALER_PATH)

print("\nModel and scaler loaded successfully!")


# ==========================================
# STEP 7: TEST THE LOADED MODEL
# ==========================================

# Take one original, unscaled test sample
sample = X_test[:1]

# Apply the same scaler used during training
sample_scaled = loaded_scaler.transform(sample)

# Convert the sample into a PyTorch tensor
sample_tensor = torch.tensor(
    sample_scaled,
    dtype=torch.float32
)

# Generate prediction
with torch.no_grad():
    output = loaded_model(sample_tensor)
    prediction = torch.argmax(output, dim=1)

print("\nPrediction from loaded model:", prediction.item())