
import torch

# Create a tensor that tracks gradients
x = torch.tensor(3.0, requires_grad=True)

# Define a mathematical expression
y = x**2 + 3*x + 2

# Calculate gradients
y.backward()

print("Input x:", x.item())

print("Output y:", y.item())

print("Gradient dy/dx:", x.grad.item())

