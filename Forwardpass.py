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

# Create some fake input data (e.g., a batch of 1 token with 100 features)
mock_input = torch.randn(1, 100)

# Path 1: Through the frozen base model
base_output = base_layer(mock_input)

# Path 2: Through the LoRA auxiliary box (Matrix A then Matrix B)
# Note: Matrix multiplication in PyTorch uses '@'
lora_output = mock_input @ matrix_A @ matrix_B

# Combine them!
final_output = base_output + lora_output

print("Data successfully routed through the LoRA architecture!")