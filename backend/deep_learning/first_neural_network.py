
import torch
import torch.nn as nn


# 1. Define the neural network architecture

class ResumeClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # Input layer: 4 features -> 16 neurons
            nn.Linear(4, 16),

            # Activation function
            nn.ReLU(),

            # Hidden layer: 16 -> 8 neurons
            nn.Linear(16, 8),

            nn.ReLU(),

            # Output layer: 8 -> 2 classes
            nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.network(x)


# 2. Create the model

model = ResumeClassifier()

print("Neural Network Architecture:")
print(model)


# 3. Create sample input data

X = torch.tensor([
    [0.8, 0.9, 0.7, 0.8],
    [0.2, 0.3, 0.4, 0.2],
    [0.9, 0.8, 0.9, 0.7],
    [0.1, 0.2, 0.3, 0.1],
    [0.7, 0.8, 0.6, 0.9],
    [0.3, 0.2, 0.1, 0.3],
    [0.85, 0.9, 0.8, 0.9],
    [0.2, 0.1, 0.3, 0.2]
], dtype=torch.float32)


# 4. Create target labels

# 1 = Suitable profile (synthetic label)
# 0 = Less suitable profile (synthetic label)

y = torch.tensor([
    1, 0, 1, 0, 1, 0, 1, 0
], dtype=torch.long)


# 5. Define loss function

criterion = nn.CrossEntropyLoss()


# 6. Define optimizer

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# 7. Training loop

epochs = 100

for epoch in range(epochs):

    # Forward propagation
    predictions = model(X)

    # Calculate loss
    loss = criterion(predictions, y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# 8. Evaluate model

model.eval()

with torch.no_grad():

    predictions = model(X)

    predicted_classes = torch.argmax(
        predictions,
        dim=1
    )

    print("\nActual Labels:")
    print(y)

    print("\nPredicted Labels:")
    print(predicted_classes)

    accuracy = (
        (predicted_classes == y).float().mean() * 100
    )

    print(f"\nTraining Accuracy: {accuracy.item():.2f}%")
