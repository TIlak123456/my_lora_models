import torch
import torch.nn as nn

# Set a random seed so our numbers stay consistent
torch.manual_seed(42)

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                        LoRA: Low-Rank Adaptation                             ║
║                     A Step-by-Step Learning Tutorial                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

THE PROBLEM LoRA SOLVES:
------------------------
Imagine you have a massive language model like GPT with billions of parameters.
Fine-tuning ALL those parameters for a specific task:
  - Requires enormous GPU memory
  - Takes forever to train
  - Creates a full copy of the model for each task

LoRA's BRILLIANT IDEA:
----------------------
Instead of updating the huge weight matrices directly, we add tiny "adapter" 
matrices alongside them. We freeze the original weights and only train the 
small adapters. This reduces trainable parameters by 10,000x or more!
""")

# =============================================================================
# STEP 1: BASE MODEL (The Giant We Don't Want to Move)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 1: CREATE AND FREEZE THE BASE MODEL                                     │
└──────────────────────────────────────────────────────────────────────────────┘

Think of the base model as a MASSIVE pre-trained brain (like GPT).
We create a simple layer with a 100x100 weight matrix = 10,000 parameters.

In real models, this could be BILLIONS of parameters!
""")

# 1. Create a standard neural network layer (Our Base Model Layer)
# This represents a 100x100 matrix of weights (10,000 parameters total)
base_layer = nn.Linear(100, 100, bias=False)

print(f"  Base layer weight shape: {base_layer.weight.shape}")
print(f"  Base layer parameters:   {base_layer.weight.numel():,} (10,000)")

# 2. FREEZE THE BASE MODEL (The LoRA Core Principle!)
# We tell PyTorch: "Do not calculate updates for these 10,000 parameters"
for param in base_layer.parameters():
    param.requires_grad = False

print("""
  🔒 BASE MODEL FROZEN!
  
  Why freeze? Because:
  - These weights already contain valuable knowledge from pre-training
  - Updating 10,000+ parameters is expensive
  - We want to PRESERVE the original model and add to it
""")

# =============================================================================
# STEP 2: LORA RANK MATRICES (The Magic Trick!)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 2: CREATE THE LoRA ADAPTER MATRICES                                     │
└──────────────────────────────────────────────────────────────────────────────┘

THE KEY INSIGHT - Low-Rank Decomposition:
-----------------------------------------
Instead of learning a full 100x100 update matrix (10,000 params), we learn:
  - Matrix A: 100 x 4  (400 params)  - "Compress" the input
  - Matrix B: 4 x 100  (400 params)  - "Expand" back to output

Total: Only 800 parameters instead of 10,000! That's 12.5x fewer!

Why does this work?
-------------------
Research shows that the "change" needed to adapt a model to a new task
lives in a LOW-DIMENSIONAL subspace. We don't need all 10,000 dimensions
to represent the update — just 4 is often enough!

The "rank" (4 in our case) controls the trade-off:
  - Higher rank = More expressive, but more parameters
  - Lower rank  = Fewer parameters, but less expressive

Visual representation:
                    
  Input (100)       Matrix A         Matrix B        Output (100)
  ┌─────────┐      ┌───────┐        ┌───────┐       ┌─────────┐
  │         │      │       │        │       │       │         │
  │   100   │ ──▶  │100 x 4│  ──▶   │4 x 100│  ──▶  │   100   │
  │ features│      │       │        │       │       │ features│
  └─────────┘      └───────┘        └───────┘       └─────────┘
                   "Bottleneck"     "Expansion"
                   (compress to     (back to full
                    rank=4)          dimension)
""")

# Define our rank (the "bottleneck" dimension)
rank = 4

# Matrix A: Goes from Input (100) down to Rank (4)
# In actual LoRA, this is initialized with random normal numbers
matrix_A = nn.Parameter(torch.randn(100, rank))

# Matrix B: Goes from Rank (4) back up to Output (100)
# In actual LoRA, this is initialized as ALL ZEROS. 
# Why? Because (Matrix B * Matrix A) = 0 at the start, meaning the model behaves exactly 
# like the original base model until it starts learning!
matrix_B = nn.Parameter(torch.zeros(rank, 100))

print(f"  Matrix A shape: {matrix_A.shape}  ({matrix_A.numel()} parameters)")
print(f"  Matrix B shape: {matrix_B.shape}   ({matrix_B.numel()} parameters)")
print(f"  Total LoRA parameters: {matrix_A.numel() + matrix_B.numel()}")
print(f"  Base model parameters: {base_layer.weight.numel()}")
print(f"  Reduction: {base_layer.weight.numel() / (matrix_A.numel() + matrix_B.numel()):.1f}x fewer parameters!")

print("""
  🎯 CLEVER INITIALIZATION:
  
  Matrix A: Random values (normal distribution)
  Matrix B: ALL ZEROS!
  
  Why zeros for B? Because A × B = 0 at the start!
  This means the model behaves EXACTLY like the original until training begins.
  No sudden changes — we start from the pre-trained model's behavior.
""")

# =============================================================================
# STEP 3: FORWARD PASS (How Data Flows Through LoRA)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 3: THE FORWARD PASS - How LoRA Actually Works                           │
└──────────────────────────────────────────────────────────────────────────────┘

When data flows through a LoRA-enhanced layer, it takes TWO parallel paths:

  ┌─────────────────────────────────────────────────────────────────────┐
  │                                                                     │
  │                    ┌─────────────────────┐                          │
  │               ┌───▶│   FROZEN BASE (W)   │───┐                      │
  │               │    │   (10,000 params)   │   │                      │
  │               │    └─────────────────────┘   │                      │
  │   INPUT ──────┤                              ├──▶ ADD ──▶ OUTPUT    │
  │     x         │    ┌─────────────────────┐   │     +                │
  │               │    │   LoRA Path         │   │                      │
  │               └───▶│   x → A → B         │───┘                      │
  │                    │   (800 params)      │                          │
  │                    └─────────────────────┘                          │
  │                                                                     │
  └─────────────────────────────────────────────────────────────────────┘

  Final Output = Base_Output + LoRA_Output
               = W·x + (B·A)·x
               = (W + B·A)·x

This is the CORE of LoRA! The base model stays frozen, and we just ADD
the small LoRA contribution on top.
""")

# Create some fake input data (e.g., a batch of 1 token with 100 features)
mock_input = torch.randn(1, 100)
print(f"  Input shape: {mock_input.shape} (1 sample, 100 features)")

# Path 1: Through the frozen base model
base_output = base_layer(mock_input)
print(f"  Path 1 - Base output shape: {base_output.shape}")

# Path 2: Through the LoRA auxiliary box (Matrix A then Matrix B)
# Note: Matrix multiplication in PyTorch uses '@'
lora_output = mock_input @ matrix_A @ matrix_B
print(f"  Path 2 - LoRA output shape: {lora_output.shape}")

# Combine them!
final_output = base_output + lora_output
print(f"  Final output shape: {final_output.shape}")

print("""
  ✅ Both paths produce the same shape output!
  
  The LoRA path: input(1,100) → A(100,4) → intermediate(1,4) → B(4,100) → output(1,100)
  
  Notice how the data gets "squeezed" through the rank-4 bottleneck,
  then expanded back. This bottleneck is what makes LoRA efficient!
""")

# =============================================================================
# STEP 4: MERGE LORA INTO BASE MODEL (Deployment Optimization)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 4: MERGING LoRA BACK INTO THE BASE MODEL                                │
└──────────────────────────────────────────────────────────────────────────────┘

After training, we have a choice:

OPTION 1: Keep LoRA separate (for flexibility)
  - Can swap different LoRA adapters for different tasks
  - Slightly slower inference (two paths)
  - Great for serving multiple tasks with one base model

OPTION 2: Merge LoRA into base weights (for speed)
  - Combine: W_new = W_original + (A × B)
  - Single path inference (faster!)
  - Permanent change — loses flexibility

The math is beautiful:
  
  During training:  output = W·x + (A·B)·x = (W + A·B)·x
  After merging:    output = W_new·x        (where W_new = W + A·B)
  
  Same result, but now it's a single matrix multiplication!
""")

# Store original weights for comparison
original_weights = base_layer.weight.clone()

# 1. Calculate the final adjustment matrix by multiplying B and A
# We transpose (.T) to align the shapes for matrix addition
lora_adjustment = (matrix_A @ matrix_B).T

print(f"  Original base weights shape: {base_layer.weight.shape}")
print(f"  LoRA adjustment shape:       {lora_adjustment.shape}")

# 2. Break the lock on the frozen base layer just for a millisecond to update it
with torch.no_grad():
    # New Weights = Original Weights + LoRA Weights
    base_layer.weight.copy_(base_layer.weight + lora_adjustment)

print(f"  Merged weights shape:        {base_layer.weight.shape}")

# Verify the merge worked
weight_change = (base_layer.weight - original_weights).abs().mean()
print(f"  Average weight change:       {weight_change:.6f}")

print("""
  ✅ LoRA MERGED SUCCESSFULLY!
  
  The base model now contains the LoRA adaptations baked in.
  We can discard matrices A and B — their knowledge is now
  permanently part of the base model weights.
""")

# =============================================================================
# SUMMARY
# =============================================================================
print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              SUMMARY                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

What we learned:

1. PROBLEM: Fine-tuning large models is expensive (memory, time, storage)

2. LoRA SOLUTION: 
   - Freeze the original model (W)
   - Add small trainable matrices A and B alongside
   - Output = W·x + A·B·x
   
3. WHY IT WORKS:
   - Model adaptations live in a low-dimensional subspace
   - We only need a small "rank" to capture the changes
   - 800 params instead of 10,000 = 12.5x reduction!

4. DEPLOYMENT:
   - Keep separate: Swap adapters for different tasks
   - Merge: Bake into weights for faster inference

REAL-WORLD IMPACT:
------------------
- GPT-3 has 175 BILLION parameters
- Full fine-tuning: 175B params × 4 bytes = 700 GB just for weights!
- LoRA (rank=16): ~0.1% of parameters = under 1 GB
- Same task performance, fraction of the cost!

╔══════════════════════════════════════════════════════════════════════════════╗
║  🎉 Congratulations! You now understand the core concepts of LoRA!           ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
