import torch
import torch.nn as nn

# Set a random seed for consistency
torch.manual_seed(42)

# Create and freeze the base layer
base_layer = nn.Linear(100, 100, bias=False)
for param in base_layer.parameters():
    param.requires_grad = False

# Define LoRA matrices
rank = 4
matrix_A = nn.Parameter(torch.randn(100, rank))
matrix_B = nn.Parameter(torch.zeros(rank, 100))

# 1. Calculate the final adjustment matrix by multiplying B and A
# We transpose (.T) to align the shapes for matrix addition
lora_adjustment = (matrix_A @ matrix_B).T

# 2. Break the lock on the frozen base layer just for a millisecond to update it
with torch.no_grad():
    # New Weights = Original Weights + LoRA Weights
    base_layer.weight.copy_(base_layer.weight + lora_adjustment)

print("LoRA box successfully merged and flattened into the base layer!")