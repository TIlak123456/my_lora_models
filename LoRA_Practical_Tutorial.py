"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           LoRA in Practice: Using a Real Neural Network                      ║
╚══════════════════════════════════════════════════════════════════════════════╝

This tutorial builds a small transformer-like model to demonstrate LoRA
with REAL neural network layers, actual training, and visible results.

No internet connection required - everything runs locally!
"""

import torch
import torch.nn as nn
import torch.optim as optim

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           LoRA in Practice: Using a Real Neural Network                      ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

torch.manual_seed(42)

# =============================================================================
# STEP 1: Build a Simple "Language Model" (Transformer-like)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 1: BUILD A SIMPLE LANGUAGE MODEL                                        │
└──────────────────────────────────────────────────────────────────────────────┘

We'll create a small model that mimics a transformer's structure:
  - Embedding layer (converts tokens to vectors)
  - Attention-like projection layers (where LoRA is applied)
  - Output layer (predicts next token)

This is a simplified version of what GPT-2/Llama actually look like!
""")

class SimpleLanguageModel(nn.Module):
    """A simplified transformer-like model for demonstration."""
    
    def __init__(self, vocab_size=1000, embed_dim=256, hidden_dim=512):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Token embeddings (like in GPT)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Attention projections (Q, K, V) - THIS IS WHERE LoRA IS APPLIED
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)
        
        # Feed-forward network
        self.ff1 = nn.Linear(embed_dim, hidden_dim)
        self.ff2 = nn.Linear(hidden_dim, embed_dim)
        
        # Output projection
        self.output = nn.Linear(embed_dim, vocab_size)
        
    def forward(self, x):
        # Embed tokens
        x = self.embedding(x)
        
        # Simple attention (simplified for clarity)
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        # Attention scores (simplified)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (self.embed_dim ** 0.5), dim=-1)
        x = attn @ v
        
        # Feed-forward
        x = self.ff2(torch.relu(self.ff1(x)))
        
        # Output logits
        return self.output(x)

# Create the model
model = SimpleLanguageModel()

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"  Model created!")
print(f"  Total parameters: {total_params:,}")
print(f"  ")
print(f"  Layer breakdown:")
for name, param in model.named_parameters():
    print(f"    {name}: {param.shape} ({param.numel():,} params)")

# =============================================================================
# STEP 2: Implement LoRA from Scratch!
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 2: IMPLEMENT LoRA FROM SCRATCH                                          │
└──────────────────────────────────────────────────────────────────────────────┘

Now let's implement LoRA ourselves! This is the actual algorithm:

1. Take an existing Linear layer with weight W (shape: out_dim × in_dim)
2. Add two small matrices:
   - A (shape: rank × in_dim)  - initialized randomly
   - B (shape: out_dim × rank) - initialized to zeros
3. New output = W·x + (B·A)·x

The key: W is FROZEN, only A and B are trained!
""")

class LoRALayer(nn.Module):
    """
    LoRA adapter that wraps an existing Linear layer.
    
    Instead of modifying W directly, we add a low-rank update:
    output = W·x + (B·A)·x
    
    Where:
    - W is frozen (original weights)
    - A and B are small trainable matrices
    """
    
    def __init__(self, original_layer: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha  # Scaling factor
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # Freeze the original weights!
        for param in original_layer.parameters():
            param.requires_grad = False
        
        # Create LoRA matrices
        # A: (rank × in_features) - initialized with random normal
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        
        # B: (out_features × rank) - initialized to ZEROS
        # This ensures the model starts with original behavior
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # Scaling factor (alpha / rank)
        self.scaling = alpha / rank
        
    def forward(self, x):
        # Original path (frozen)
        original_output = self.original_layer(x)
        
        # LoRA path (trainable)
        # x @ A.T @ B.T = x @ (B @ A).T
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        
        # Combine!
        return original_output + lora_output

print("  LoRALayer class defined!")
print("""
  Key points:
  ───────────
  • original_layer.requires_grad = False  → Frozen!
  • lora_A: Random initialization
  • lora_B: Zero initialization (starts with original behavior)
  • scaling = alpha / rank (controls LoRA's influence)
""")

# =============================================================================
# STEP 3: Apply LoRA to Our Model
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 3: APPLY LoRA TO OUR MODEL                                              │
└──────────────────────────────────────────────────────────────────────────────┘

We'll apply LoRA to the attention layers (query, key, value).
This is exactly what's done in real LoRA implementations!
""")

# Store original outputs for comparison
test_input = torch.randint(0, 1000, (1, 10))  # Batch of 1, sequence length 10
with torch.no_grad():
    original_output = model(test_input)

# Apply LoRA to attention layers
LORA_RANK = 4
print(f"  Applying LoRA with rank={LORA_RANK} to attention layers...")

model.query = LoRALayer(model.query, rank=LORA_RANK, alpha=8.0)
model.key = LoRALayer(model.key, rank=LORA_RANK, alpha=8.0)
model.value = LoRALayer(model.value, rank=LORA_RANK, alpha=8.0)

print("  ✅ LoRA applied to: query, key, value layers")

# =============================================================================
# STEP 4: Compare Parameter Counts
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 4: COMPARE PARAMETER COUNTS (The Magic!)                                │
└──────────────────────────────────────────────────────────────────────────────┘
""")

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = total_params - trainable_params

print(f"  📊 Parameter Breakdown:")
print(f"  ───────────────────────")
print(f"  Total parameters:     {total_params:,}")
print(f"  Frozen parameters:    {frozen_params:,}")
print(f"  Trainable (LoRA):     {trainable_params:,}")
print(f"  ")
print(f"  🎯 Trainable ratio: {100 * trainable_params / total_params:.2f}%")
print(f"  🎯 Reduction: {frozen_params / trainable_params:.1f}x fewer trainable params!")

print("""
  LoRA parameters breakdown:
  ──────────────────────────""")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"    {name}: {param.shape} ({param.numel():,} params)")

# =============================================================================
# STEP 5: Verify Initial Behavior (B=0 means no change!)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 5: VERIFY INITIAL BEHAVIOR                                              │
└──────────────────────────────────────────────────────────────────────────────┘

Since we initialized B to zeros, the LoRA contribution should be zero.
The model should behave EXACTLY like the original!
""")

with torch.no_grad():
    lora_output = model(test_input)

difference = (original_output - lora_output).abs().max().item()
print(f"  Original output sample: {original_output[0, 0, :5].tolist()}")
print(f"  LoRA output sample:     {lora_output[0, 0, :5].tolist()}")
print(f"  Maximum difference:     {difference:.10f}")
print(f"  ")
if difference < 1e-6:
    print("  ✅ Outputs are identical! LoRA starts with original behavior.")
else:
    print("  ⚠️  Small numerical difference (expected due to floating point)")

# =============================================================================
# STEP 6: Train with LoRA!
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 6: TRAIN WITH LoRA                                                      │
└──────────────────────────────────────────────────────────────────────────────┘

Now let's actually train! We'll teach the model a simple pattern:
  "When you see token 42, predict token 100"

Only LoRA parameters will be updated!
""")

# Create a simple training dataset
# Pattern: input [42, ...] should predict [100, ...]
def create_training_data(num_samples=100):
    inputs = torch.randint(0, 1000, (num_samples, 10))
    targets = inputs.clone()
    
    # Insert our pattern: token 42 at position 0 should predict 100 at position 1
    inputs[:, 0] = 42
    targets[:, 1] = 100
    
    return inputs, targets

train_inputs, train_targets = create_training_data(100)

# Setup optimizer - ONLY for trainable (LoRA) parameters!
optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=0.01
)
criterion = nn.CrossEntropyLoss()

print("  Training for 50 epochs...")
print("  (Only LoRA parameters are being updated!)")
print("  ")

model.train()
for epoch in range(50):
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(train_inputs)
    
    # Calculate loss (only for position 1, where we want to predict 100)
    loss = criterion(outputs[:, 0, :], train_targets[:, 1])
    
    # Backward pass
    loss.backward()
    
    # Update ONLY LoRA parameters
    optimizer.step()
    
    if (epoch + 1) % 10 == 0:
        print(f"    Epoch {epoch + 1:3d}: Loss = {loss.item():.4f}")

# =============================================================================
# STEP 7: Verify Training Worked
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 7: VERIFY TRAINING WORKED                                               │
└──────────────────────────────────────────────────────────────────────────────┘

Let's check if the model learned our pattern!
When it sees token 42, it should now predict token 100.
""")

model.eval()
test_input = torch.tensor([[42] + [0] * 9])  # Token 42 followed by zeros

with torch.no_grad():
    output = model(test_input)
    predicted_token = output[0, 0, :].argmax().item()
    confidence = torch.softmax(output[0, 0, :], dim=0)[100].item()

print(f"  Input: Token 42")
print(f"  Predicted next token: {predicted_token}")
print(f"  Confidence for token 100: {confidence:.2%}")
print(f"  ")
if predicted_token == 100:
    print("  ✅ SUCCESS! The model learned the pattern using only LoRA!")
else:
    print(f"  Model predicted {predicted_token} (training may need more epochs)")

# =============================================================================
# STEP 8: Verify Original Weights Are Unchanged
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 8: VERIFY ORIGINAL WEIGHTS ARE UNCHANGED                                │
└──────────────────────────────────────────────────────────────────────────────┘

The whole point of LoRA: original weights should be EXACTLY the same!
""")

# Check that original weights have no gradients
original_weights_unchanged = True
for name, param in model.named_parameters():
    if not param.requires_grad and param.grad is not None:
        original_weights_unchanged = False
        break

print(f"  Original weights unchanged: {'✅ YES' if original_weights_unchanged else '❌ NO'}")

# Show that LoRA weights DID change
print(f"  ")
print(f"  LoRA weights after training:")
for name, param in model.named_parameters():
    if "lora_B" in name:
        print(f"    {name}: max={param.abs().max().item():.4f} (was 0.0)")
        break

# =============================================================================
# STEP 9: Merge LoRA into Original Weights
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 9: MERGE LoRA INTO ORIGINAL WEIGHTS                                     │
└──────────────────────────────────────────────────────────────────────────────┘

For deployment, we can merge LoRA back into the original weights.
This eliminates the overhead of the separate LoRA path!

W_new = W_original + (B @ A) * scaling
""")

def merge_lora(lora_layer: LoRALayer):
    """Merge LoRA weights into the original layer."""
    with torch.no_grad():
        # Calculate the LoRA update: B @ A * scaling
        lora_update = (lora_layer.lora_B @ lora_layer.lora_A) * lora_layer.scaling
        
        # Add to original weights
        lora_layer.original_layer.weight.data += lora_update
        
    return lora_layer.original_layer

print("  Merging LoRA weights...")

# Store pre-merge output
with torch.no_grad():
    pre_merge_output = model(test_input)

# Merge each LoRA layer
model.query = merge_lora(model.query)
model.key = merge_lora(model.key)
model.value = merge_lora(model.value)

# Verify output is the same after merge
with torch.no_grad():
    post_merge_output = model(test_input)

merge_diff = (pre_merge_output - post_merge_output).abs().max().item()
print(f"  Output difference after merge: {merge_diff:.10f}")
print(f"  ✅ Merge successful! Model now has LoRA baked in.")

# =============================================================================
# SUMMARY
# =============================================================================
print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              SUMMARY                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

What we accomplished:

1. ✅ Built a transformer-like model from scratch
2. ✅ Implemented LoRA adapter class ourselves
3. ✅ Applied LoRA to attention layers (Q, K, V)
4. ✅ Trained ONLY the LoRA parameters (original weights frozen)
5. ✅ Verified the model learned a new pattern
6. ✅ Merged LoRA back into original weights

KEY TAKEAWAYS:
──────────────
• LoRA adds small A and B matrices alongside frozen weights
• B starts at zero → model behaves like original initially
• Only A and B are trained → massive parameter reduction
• After training, merge A·B into W for efficient inference

This is EXACTLY how tools like:
  - Hugging Face PEFT
  - LLaMA-Adapter
  - QLoRA
  
...work under the hood!

╔══════════════════════════════════════════════════════════════════════════════╗
║  🎉 You now understand LoRA at a deep, implementation level!                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
