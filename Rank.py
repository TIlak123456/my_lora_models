import torch
import torch.nn as nn

# Define our rank
rank = 4

# Matrix A: Goes from Input (100) down to Rank (4)
# In actual LoRA, this is initialized with random normal numbers
matrix_A = nn.Parameter(torch.randn(100, rank))

# Matrix B: Goes from Rank (4) back up to Output (100)
# In actual LoRA, this is initialized as ALL ZEROS. 
# Why? Because (Matrix B * Matrix A) = 0 at the start, meaning the model behaves exactly 
# like the original base model until it starts learning!
matrix_B = nn.Parameter(torch.zeros(rank, 100))

print(num_parameters := matrix_A.numel() + matrix_B.numel(), "trainable parameters created.")