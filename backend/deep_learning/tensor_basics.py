
import torch

# 1. Create a scalar (0D tensor)
scalar = torch.tensor(5)

# 2. Create a vector (1D tensor)
vector = torch.tensor([1, 2, 3, 4])

# 3. Create a matrix (2D tensor)
matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

# 4. Create a 3D tensor
tensor_3d = torch.tensor([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

print("Scalar:")
print(scalar)

print("\nVector:")
print(vector)

print("\nMatrix:")
print(matrix)

print("\n3D Tensor:")
print(tensor_3d)

# 5. Check dimensions
print("\nTensor Dimensions:")

print("Scalar:", scalar.ndim)
print("Vector:", vector.ndim)
print("Matrix:", matrix.ndim)
print("3D Tensor:", tensor_3d.ndim)

# 6. Check shapes
print("\nTensor Shapes:")

print("Scalar:", scalar.shape)
print("Vector:", vector.shape)
print("Matrix:", matrix.shape)
print("3D Tensor:", tensor_3d.shape)

# 7. Check data types
print("\nData Types:")

print("Scalar:", scalar.dtype)
print("Vector:", vector.dtype)
print("Matrix:", matrix.dtype)
