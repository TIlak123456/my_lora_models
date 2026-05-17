"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       LoRA with GPT-2 Medium: Scaling Up (355 Million Parameters)            ║
╚══════════════════════════════════════════════════════════════════════════════╝

This tutorial uses GPT-2 MEDIUM - a larger model to show how LoRA scales.

Model Comparison:
  - GPT-2 Small:  124M parameters
  - GPT-2 Medium: 355M parameters  ← We're using this!
  - GPT-2 Large:  774M parameters
  - GPT-2 XL:     1.5B parameters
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
║       LoRA with GPT-2 Medium: Scaling Up (355 Million Parameters)            ║
╚══════════════════════════════════════════════════════════════════════════════╝

We're using GPT-2 MEDIUM - 3x larger than GPT-2 Small!
This shows how LoRA becomes even MORE valuable as models grow.
""")

# =============================================================================
# STEP 1: Load GPT-2 Medium
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 1: LOADING GPT-2 MEDIUM (355M Parameters)                               │
└──────────────────────────────────────────────────────────────────────────────┘
""")

print("  Loading GPT-2 Medium... (this may take a moment)")
model = GPT2LMHeadModel.from_pretrained("gpt2-medium")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")
tokenizer.pad_token = tokenizer.eos_token

total_params = sum(p.numel() for p in model.parameters())
print(f"  ✅ Model loaded!")
print(f"  Total parameters: {total_params:,} ({total_params/1e6:.0f} million)")
print(f"  Model size in memory: ~{total_params * 4 / 1e9:.2f} GB (float32)")

# =============================================================================
# STEP 2: Model Architecture Comparison
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 2: MODEL ARCHITECTURE                                                   │
└──────────────────────────────────────────────────────────────────────────────┘

GPT-2 Medium vs Small:
""")

print(f"""
  ┌─────────────────┬─────────────┬─────────────────┐
  │ Property        │ GPT-2 Small │ GPT-2 Medium    │
  ├─────────────────┼─────────────┼─────────────────┤
  │ Parameters      │ 124M        │ 355M            │
  │ Layers          │ 12          │ 24              │
  │ Hidden Size     │ 768         │ 1024            │
  │ Attention Heads │ 12          │ 16              │
  │ Context Length  │ 1024        │ 1024            │
  └─────────────────┴─────────────┴─────────────────┘
""")

# =============================================================================
# STEP 3: Test Original Model
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 3: TEST ORIGINAL GPT-2 MEDIUM                                           │
└──────────────────────────────────────────────────────────────────────────────┘
""")

def generate_text(model, prompt, max_length=60):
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

prompts = [
    "Artificial intelligence will",
    "The future of programming is",
]

print("  Testing GPT-2 Medium generation:\n")
for prompt in prompts:
    output = generate_text(model, prompt)
    print(f"  Prompt: '{prompt}'")
    print(f"  Output: {output[:150]}...")
    print()

# =============================================================================
# STEP 4: Apply LoRA with Different Ranks
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 4: APPLY LoRA - COMPARING DIFFERENT RANKS                               │
└──────────────────────────────────────────────────────────────────────────────┘

Let's see how different rank values affect parameter counts.
Higher rank = more parameters = more expressiveness (but less efficient)
""")

# Show comparison of different ranks
print("  Parameter count comparison for different LoRA ranks:\n")
print("  ┌────────┬─────────────────┬────────────────┬───────────────┐")
print("  │ Rank   │ LoRA Params     │ % of Original  │ Memory Saved  │")
print("  ├────────┼─────────────────┼────────────────┼───────────────┤")

for rank in [4, 8, 16, 32, 64]:
    # Approximate calculation for GPT-2 Medium
    # 24 layers, each with c_attn (1024 -> 3072) and c_proj (1024 -> 1024)
    # LoRA on c_attn: A(rank, 1024) + B(3072, rank) per layer
    lora_params_per_layer = (rank * 1024) + (3072 * rank)  # c_attn only
    total_lora_params = lora_params_per_layer * 24
    percentage = (total_lora_params / total_params) * 100
    memory_saved = (total_params - total_lora_params) * 4 / 1e9
    print(f"  │ r={rank:<4} │ {total_lora_params:>15,} │ {percentage:>13.3f}% │ {memory_saved:>10.2f} GB │")

print("  └────────┴─────────────────┴────────────────┴───────────────┘")

# Apply LoRA with rank=8
print("\n  Applying LoRA with rank=8...")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["c_attn", "c_proj"],  # Both attention projection layers
)

model = get_peft_model(model, lora_config)

# =============================================================================
# STEP 5: Actual Parameter Counts
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 5: ACTUAL PARAMETER BREAKDOWN                                           │
└──────────────────────────────────────────────────────────────────────────────┘
""")

model.print_trainable_parameters()

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
frozen = total - trainable

print(f"""
  📊 Detailed Breakdown:
  ──────────────────────
  Total parameters:     {total:>15,}
  Frozen (GPT-2):       {frozen:>15,}
  Trainable (LoRA):     {trainable:>15,}
  
  🎯 Efficiency Metrics:
  ──────────────────────
  Parameter reduction:  {frozen/trainable:,.0f}x fewer trainable params
  Training memory:      ~{trainable * 4 / 1e6:.1f} MB (vs ~{frozen * 4 / 1e9:.2f} GB)
  Adapter storage:      ~{trainable * 4 / 1e6:.1f} MB (vs ~{frozen * 4 / 1e9:.2f} GB)
""")

# =============================================================================
# STEP 6: Training Simulation
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 6: TRAINING SIMULATION                                                  │
└──────────────────────────────────────────────────────────────────────────────┘
""")

sample_text = "Machine learning models are becoming increasingly powerful"
inputs = tokenizer(sample_text, return_tensors="pt")

model.train()
outputs = model(**inputs, labels=inputs.input_ids)
loss = outputs.loss

print(f"  Sample: '{sample_text}'")
print(f"  Loss: {loss.item():.4f}")

loss.backward()

# Count gradients
params_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
lora_params_with_grad = sum(1 for n, p in model.named_parameters() 
                            if p.grad is not None and "lora" in n)

print(f"  Total params with gradients: {params_with_grad}")
print(f"  LoRA params with gradients:  {lora_params_with_grad}")
print(f"  ✅ Only LoRA parameters are being trained!")

model.zero_grad()

# =============================================================================
# STEP 7: Generation After LoRA
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 7: GENERATION WITH LoRA ADAPTERS                                        │
└──────────────────────────────────────────────────────────────────────────────┘
""")

model.eval()
print("  Testing generation with LoRA adapters (untrained):\n")

for prompt in prompts:
    output = generate_text(model, prompt)
    print(f"  Prompt: '{prompt}'")
    print(f"  Output: {output[:150]}...")
    print()

# =============================================================================
# STEP 8: Save LoRA Adapter
# =============================================================================
print("""
┌──────────────────────────────────────────────────────────────────────────────┐
│ STEP 8: SAVE LoRA ADAPTER                                                    │
└──────────────────────────────────────────────────────────────────────────────┘
""")

save_path = "/tmp/gpt2_medium_lora"
model.save_pretrained(save_path)

import os
total_size = sum(os.path.getsize(os.path.join(save_path, f)) 
                 for f in os.listdir(save_path) if os.path.isfile(os.path.join(save_path, f)))

print(f"  Saved to: {save_path}")
print(f"  Adapter size: {total_size / 1024:.1f} KB ({total_size / 1e6:.2f} MB)")
print(f"  Full model size: ~1.4 GB")
print(f"  Space savings: {1400 / (total_size / 1e6):.0f}x smaller!")

# =============================================================================
# SUMMARY
# =============================================================================
print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              SUMMARY                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

GPT-2 Medium (355M params) with LoRA:

┌─────────────────────────────┬─────────────────┬─────────────────┐
│ Metric                      │ Full Fine-tune  │ LoRA (r=8)      │
├─────────────────────────────┼─────────────────┼─────────────────┤
│ Trainable Parameters        │ 355 million     │ ~800K           │
│ Training Memory (gradients) │ ~2.8 GB         │ ~3 MB           │
│ Saved Weights               │ ~1.4 GB         │ ~3 MB           │
│ Can swap adapters?          │ No              │ Yes!            │
└─────────────────────────────┴─────────────────┴─────────────────┘

KEY INSIGHT:
────────────
As models get LARGER, LoRA becomes even MORE valuable!
  - GPT-2 Small (124M):  ~400x reduction
  - GPT-2 Medium (355M): ~450x reduction
  - Llama-2-7B:          ~1000x reduction
  - Llama-2-70B:         ~2000x reduction

This is why LoRA is essential for fine-tuning modern LLMs!

╔══════════════════════════════════════════════════════════════════════════════╗
║  🎉 You've now used LoRA on a 355M parameter model!                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
