import torch
import torch.nn as nn

# Set a random seed so our numbers stay consistent
torch.manual_seed(42)

# 1. Create a standard neural network layer (Our Base Model Layer)
# This represents a 100x100 matrix of weights (10,000 parameters total)
base_layer = nn.Linear(100, 100, bias=False)

# 2. FREEZE THE BASE MODEL (The LoRA Core Principle!)
# We tell PyTorch: "Do not calculate updates for these 10,000 parameters"
for param in base_layer.parameters():
    param.requires_grad = False

print("Base layer created and frozen successfully!")