import torch

x = torch.randn(1000, 1000)
y = torch.matmul(x, x)

print("CPU computation successful:", y.shape)
print("MPS available:", torch.backends.mps.is_available())