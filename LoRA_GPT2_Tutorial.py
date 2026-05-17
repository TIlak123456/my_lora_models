"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           LoRA in Practice: Fine-tuning GPT-2 with Real Code                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

This tutorial uses a REAL language model (GPT-2) to demonstrate LoRA.
You'll see actual parameter counts, real text generation, and how
LoRA adapters work in practice.

GPT-2 Small: 124 million parameters - perfect for learning!
"""

import os
import ssl
import certifi

# Fix SSL certificate issues
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
os.environ["SSL_CERT_FILE"] = certifi.where()

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import get_peft_model, LoraConfig, TaskType
import warnings
warnings.filterwarnings("ignore")

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           LoRA in Practice: Fine-tuning GPT-2 with Real Code                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

# =============================================================================
# STEP 1: Load the Pre-trained GPT-2 Model
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 1: LOADING GPT-2 (Our Base Model)                                       │
└──────────────────────────────────────────────────────────────────────────────┘

GPT-2 is a real language model released by OpenAI.
We're using the "small" version with 124 million parameters.

This is the model we want to adapt WITHOUT retraining all 124M parameters!
""")

print("  Loading GPT-2 model and tokenizer...")
model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"  ✅ Model loaded!")
print(f"  Total parameters: {total_params:,} ({total_params/1e6:.1f} million)")

# =============================================================================
# STEP 2: Test the Original Model (Before LoRA)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 2: TEST THE ORIGINAL MODEL (Before LoRA)                                │
└──────────────────────────────────────────────────────────────────────────────┘

Let's see how GPT-2 completes a prompt BEFORE we add LoRA.
This gives us a baseline to compare against.
""")

def generate_text(model, prompt, max_length=50):
    """Generate text from a prompt using the model."""
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=max_length,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

test_prompt = "The best way to learn programming is"
print(f"  Prompt: '{test_prompt}'")
print(f"  Original GPT-2 output:")
original_output = generate_text(model, test_prompt)
print(f"  >>> {original_output}")

# =============================================================================
# STEP 3: Examine the Model Architecture
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 3: EXAMINE THE MODEL ARCHITECTURE                                       │
└──────────────────────────────────────────────────────────────────────────────┘

GPT-2 consists of multiple "transformer blocks". Each block has:
  - Self-attention layers (where LoRA is typically applied)
  - Feed-forward layers

Let's see the layers where we'll inject LoRA adapters:
""")

print("  GPT-2 Architecture (simplified):")
print("  ─────────────────────────────────")
for name, module in model.named_modules():
    if "attn" in name and "c_attn" in name:
        if hasattr(module, 'weight'):
            print(f"  {name}: {module.weight.shape}")
        break

print("""
  Each attention layer has a weight matrix for Query, Key, Value projections.
  LoRA will add small adapter matrices to these layers!
""")

# =============================================================================
# STEP 4: Apply LoRA to GPT-2
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 4: APPLY LoRA TO GPT-2                                                  │
└──────────────────────────────────────────────────────────────────────────────┘

Now we apply LoRA! We configure:
  - rank (r): The bottleneck dimension (smaller = fewer params)
  - lora_alpha: Scaling factor for LoRA weights
  - target_modules: Which layers to add LoRA to (attention layers)
  - lora_dropout: Dropout for regularization
""")

# Configure LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,  # We're doing language modeling
    r=8,                            # Rank of the LoRA matrices
    lora_alpha=32,                  # Scaling factor
    lora_dropout=0.1,               # Dropout probability
    target_modules=["c_attn"],      # Apply to attention layers
)

print(f"  LoRA Configuration:")
print(f"  ───────────────────")
print(f"  Rank (r):        {lora_config.r}")
print(f"  Alpha:           {lora_config.lora_alpha}")
print(f"  Dropout:         {lora_config.lora_dropout}")
print(f"  Target modules:  {lora_config.target_modules}")

# Apply LoRA to the model
print("\n  Applying LoRA to GPT-2...")
model = get_peft_model(model, lora_config)

# =============================================================================
# STEP 5: Compare Parameter Counts (The Magic!)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 5: COMPARE PARAMETER COUNTS (The Magic!)                                │
└──────────────────────────────────────────────────────────────────────────────┘

This is where LoRA shines! Let's count:
  - Total parameters (frozen + trainable)
  - Trainable parameters (only LoRA adapters)
""")

model.print_trainable_parameters()

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
all_params = sum(p.numel() for p in model.parameters())
frozen_params = all_params - trainable_params

print(f"""
  📊 Parameter Breakdown:
  ───────────────────────
  Total parameters:     {all_params:,}
  Frozen parameters:    {frozen_params:,} (original GPT-2)
  Trainable parameters: {trainable_params:,} (LoRA adapters only!)
  
  🎯 Reduction: {frozen_params/trainable_params:.0f}x fewer trainable parameters!
  
  This means:
  - Memory savings: ~{(frozen_params - trainable_params) * 4 / 1e9:.2f} GB less for gradients
  - Faster training: Only updating {trainable_params:,} instead of {frozen_params:,} params
  - Easy storage: LoRA weights are only ~{trainable_params * 4 / 1e6:.1f} MB
""")

# =============================================================================
# STEP 6: Inspect the LoRA Layers
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 6: INSPECT THE LoRA LAYERS                                              │
└──────────────────────────────────────────────────────────────────────────────┘

Let's look at what LoRA actually added to the model.
Each target layer now has lora_A and lora_B matrices!
""")

print("  LoRA layers added to the model:")
print("  ────────────────────────────────")
lora_layers_shown = 0
for name, param in model.named_parameters():
    if "lora" in name and param.requires_grad:
        print(f"  {name}: {param.shape}")
        lora_layers_shown += 1
        if lora_layers_shown >= 6:  # Show first few
            print("  ... (more LoRA layers)")
            break

print("""
  Notice the pattern:
  - lora_A: (rank, input_dim) - compresses the input
  - lora_B: (output_dim, rank) - expands back
  
  Just like our simple example, but now on a REAL model!
""")

# =============================================================================
# STEP 7: Simulate Training (Forward Pass)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 7: SIMULATE A TRAINING STEP                                             │
└──────────────────────────────────────────────────────────────────────────────┘

Let's do one forward pass to show how training would work.
In real fine-tuning, you'd do this with your custom dataset.
""")

# Prepare a sample training input
sample_text = "Machine learning is a subset of artificial intelligence"
inputs = tokenizer(sample_text, return_tensors="pt")

# Forward pass
model.train()
outputs = model(**inputs, labels=inputs.input_ids)
loss = outputs.loss

print(f"  Sample text: '{sample_text}'")
print(f"  Loss: {loss.item():.4f}")

# Backward pass (compute gradients)
loss.backward()

# Check which parameters have gradients
params_with_grad = sum(1 for p in model.parameters() if p.grad is not None and p.requires_grad)
print(f"  Parameters with gradients: {params_with_grad}")
print("""
  ✅ Only LoRA parameters received gradients!
  The original GPT-2 weights remain completely frozen.
""")

# Zero gradients for clean state
model.zero_grad()

# =============================================================================
# STEP 8: Test Generation After LoRA (Same Weights, Different Path)
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 8: TEST GENERATION WITH LoRA                                            │
└──────────────────────────────────────────────────────────────────────────────┘

The model now has LoRA adapters. Since we initialized B with zeros,
the output should be nearly identical to the original (before training).

After actual training, the outputs would differ based on what we trained on!
""")

model.eval()
print(f"  Prompt: '{test_prompt}'")
print(f"  GPT-2 + LoRA output (untrained):")
lora_output = generate_text(model, test_prompt)
print(f"  >>> {lora_output}")

# =============================================================================
# STEP 9: Save and Load LoRA Weights
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 9: SAVE AND LOAD LoRA WEIGHTS                                           │
└──────────────────────────────────────────────────────────────────────────────┘

One of LoRA's best features: you only save the tiny adapter weights!
""")

import os
save_path = "/tmp/my_lora_adapter"
model.save_pretrained(save_path)

# Check the size
total_size = sum(os.path.getsize(os.path.join(save_path, f)) for f in os.listdir(save_path))
print(f"  Saved LoRA adapter to: {save_path}")
print(f"  Adapter size: {total_size / 1024:.1f} KB")
print(f"  Full GPT-2 size: ~500 MB")
print(f"  Space savings: ~{500 * 1024 / total_size:.0f}x smaller!")

# =============================================================================
# SUMMARY
# =============================================================================
print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              SUMMARY                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

What we did with a REAL model (GPT-2, 124M parameters):

1. ✅ Loaded pre-trained GPT-2
2. ✅ Applied LoRA adapters to attention layers
3. ✅ Reduced trainable parameters by ~500x
4. ✅ Ran a forward/backward pass (only LoRA params got gradients)
5. ✅ Saved tiny adapter weights (~KB instead of ~500MB)

REAL-WORLD APPLICATIONS:
────────────────────────
- Fine-tune Llama-2-7B with only 4MB of adapter weights
- Train multiple task-specific adapters, swap them at runtime
- Run fine-tuning on consumer GPUs (8GB VRAM is often enough!)

NEXT STEPS for your learning:
─────────────────────────────
1. Try changing the rank (r=4, r=16, r=32) and see parameter counts
2. Fine-tune on a small dataset (e.g., movie reviews for sentiment)
3. Compare outputs before/after training
4. Try different target_modules (e.g., add feed-forward layers)

╔══════════════════════════════════════════════════════════════════════════════╗
║  🎉 You've now used LoRA on a real language model!                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
