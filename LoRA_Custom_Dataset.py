"""
LoRA Training with Custom Dataset + Hyperparameter Guide
=========================================================

This tutorial covers:
1. Loading your own text data for training
2. Understanding LoRA hyperparameters (r, alpha, dropout, target_modules)
3. Training and evaluating the model
"""

import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import get_peft_model, LoraConfig, TaskType

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_PATH = "./base_model_original"
OUTPUT_DIR = "/Users/tilak/my_lora_models"

# =============================================================================
# LoRA HYPERPARAMETERS EXPLAINED
# =============================================================================
print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    LoRA HYPERPARAMETERS GUIDE                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────────────────────────────────────────┐
│  PARAMETER: r (rank)                                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  What: Size of the low-rank matrices A and B                                │
│  Range: 1 to 64 (typical: 4, 8, 16, 32)                                     │
│                                                                             │
│  r=4:  Fewer params, faster, may underfit complex tasks                     │
│  r=8:  Good balance (default)                                               │
│  r=16: More capacity, better for complex tasks                              │
│  r=64: Near full fine-tuning capacity, slower                               │
│                                                                             │
│  Rule: Start with r=8, increase if model doesn't learn well                 │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│  PARAMETER: lora_alpha (scaling factor)                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  What: Multiplier for LoRA weights: scaling = alpha / r                     │
│  Typical: 16, 32, or same as r                                              │
│                                                                             │
│  alpha=r:    scaling=1, conservative updates                                │
│  alpha=2*r:  scaling=2, stronger LoRA influence                             │
│  alpha=4*r:  scaling=4, very strong (may destabilize)                       │
│                                                                             │
│  Rule: alpha=32 with r=8 gives scaling=4 (common default)                   │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│  PARAMETER: lora_dropout                                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│  What: Dropout applied to LoRA layers during training                       │
│  Range: 0.0 to 0.5                                                          │
│                                                                             │
│  0.0:  No dropout, may overfit on small datasets                            │
│  0.05: Light regularization                                                 │
│  0.1:  Standard (good default)                                              │
│  0.2+: Heavy regularization for very small datasets                         │
│                                                                             │
│  Rule: Use 0.1 for most cases, increase if overfitting                      │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│  PARAMETER: target_modules                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  What: Which layers to apply LoRA to                                        │
│                                                                             │
│  GPT-2 layers:                                                              │
│    "c_attn"  - Combined Q, K, V attention (most important)                  │
│    "c_proj"  - Attention output projection                                  │
│    "c_fc"    - Feed-forward first layer                                     │
│    "lm_head" - Final output layer                                           │
│                                                                             │
│  LLaMA/Mistral layers:                                                      │
│    "q_proj", "k_proj", "v_proj" - Separate attention projections            │
│    "o_proj"  - Output projection                                            │
│    "gate_proj", "up_proj", "down_proj" - MLP layers                         │
│                                                                             │
│  Rule: Start with attention layers only, add more if needed                 │
└─────────────────────────────────────────────────────────────────────────────┘
""")

# =============================================================================
# CUSTOM DATASET
# =============================================================================
print("=" * 70)
print("STEP 1: PREPARE CUSTOM DATASET")
print("=" * 70)
print("""
You can train on any text data. Here are some examples:
""")

# Example 1: Style transfer - make model write like a pirate
pirate_data = [
    "Ahoy matey! The treasure be hidden on the island, arr!",
    "Shiver me timbers! That be the finest ship I ever seen!",
    "Yo ho ho! We sail at dawn for adventure and gold!",
    "Avast ye landlubbers! The captain demands respect!",
    "Blimey! The kraken attacks from the depths below!",
]

# Example 2: Technical writing style
technical_data = [
    "The system architecture consists of three main components: the API layer, the business logic layer, and the data access layer.",
    "To implement this feature, first initialize the configuration object, then call the setup method with the required parameters.",
    "Error handling should follow the try-catch pattern, with specific exceptions logged for debugging purposes.",
    "The database schema includes normalized tables for users, transactions, and audit logs.",
    "Performance optimization was achieved through caching, connection pooling, and query optimization.",
]

# Example 3: Conversational/helpful assistant
assistant_data = [
    "I'd be happy to help you with that! Let me explain step by step.",
    "That's a great question! Here's what you need to know.",
    "I understand your concern. Let me provide some guidance.",
    "Absolutely! I can walk you through the process.",
    "No problem at all! Here's a simple solution for you.",
]

# Choose which dataset to use
DATASETS = {
    "pirate": pirate_data,
    "technical": technical_data,
    "assistant": assistant_data,
}

# You can change this to train on different styles
SELECTED_DATASET = "assistant"
training_data = DATASETS[SELECTED_DATASET]

print(f"Selected dataset: '{SELECTED_DATASET}' ({len(training_data)} examples)")
print(f"Sample: \"{training_data[0][:60]}...\"")
print()

# =============================================================================
# LOAD MODEL
# =============================================================================
print("=" * 70)
print("STEP 2: LOAD BASE MODEL")
print("=" * 70)

model = GPT2LMHeadModel.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

print(f"Loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
print()

# =============================================================================
# CONFIGURE LoRA WITH DIFFERENT SETTINGS
# =============================================================================
print("=" * 70)
print("STEP 3: CONFIGURE LoRA")
print("=" * 70)

# Try different configurations!
LORA_CONFIGS = {
    "minimal": {
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.05,
        "target_modules": ["c_attn"],
        "description": "Minimal: fewest params, fastest training"
    },
    "balanced": {
        "r": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "target_modules": ["c_attn"],
        "description": "Balanced: good default for most tasks"
    },
    "aggressive": {
        "r": 16,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "target_modules": ["c_attn", "c_proj"],
        "description": "Aggressive: more capacity, slower"
    },
    "maximum": {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.1,
        "target_modules": ["c_attn", "c_proj", "c_fc"],
        "description": "Maximum: highest capacity, slowest"
    },
}

# Choose configuration
SELECTED_CONFIG = "balanced"
config = LORA_CONFIGS[SELECTED_CONFIG]

print(f"Selected config: '{SELECTED_CONFIG}'")
print(f"  {config['description']}")
print(f"  r={config['r']}, alpha={config['lora_alpha']}, dropout={config['lora_dropout']}")
print(f"  target_modules={config['target_modules']}")
print()

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=config["r"],
    lora_alpha=config["lora_alpha"],
    lora_dropout=config["lora_dropout"],
    target_modules=config["target_modules"],
)

model = get_peft_model(model, lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
print()

# =============================================================================
# TRAINING
# =============================================================================
print("=" * 70)
print("STEP 4: TRAIN")
print("=" * 70)

EPOCHS = 20
LEARNING_RATE = 1e-4

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE
)

model.train()
print(f"Training for {EPOCHS} epochs on {len(training_data)} examples...")
print("-" * 50)

loss_history = []
for epoch in range(EPOCHS):
    total_loss = 0
    for text in training_data:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        outputs = model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(training_data)
    loss_history.append(avg_loss)
    
    # Progress bar
    bar = "█" * int(30 * (epoch + 1) / EPOCHS)
    print(f"  Epoch {epoch+1:2d}/{EPOCHS} [{bar:<30}] Loss: {avg_loss:.4f}")

print("-" * 50)
print(f"Training complete! Loss: {loss_history[0]:.4f} → {loss_history[-1]:.4f}")
print()

# =============================================================================
# TEST THE MODEL
# =============================================================================
print("=" * 70)
print("STEP 5: TEST GENERATION")
print("=" * 70)

model.eval()

# Test prompts based on training style
test_prompts = {
    "pirate": ["The ship", "Ahoy", "The treasure"],
    "technical": ["The system", "To implement", "The database"],
    "assistant": ["I would", "That's a", "Let me"],
}

prompts = test_prompts[SELECTED_DATASET]

print(f"Testing with prompts related to '{SELECTED_DATASET}' style:\n")

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=50,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            attention_mask=inputs.attention_mask
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  Prompt: '{prompt}'")
    print(f"  Output: {generated}")
    print()

# =============================================================================
# SAVE
# =============================================================================
print("=" * 70)
print("STEP 6: SAVE MODEL")
print("=" * 70)

save_name = f"lora_{SELECTED_DATASET}_{SELECTED_CONFIG}"
save_path = os.path.join(OUTPUT_DIR, save_name)

# Merge and save
merged_model = model.merge_and_unload()
merged_model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

size = sum(os.path.getsize(os.path.join(save_path, f)) 
           for f in os.listdir(save_path) if os.path.isfile(os.path.join(save_path, f)))

print(f"Saved to: {save_path}")
print(f"Size: {size / 1e6:.1f} MB")
print()

# =============================================================================
# SUMMARY
# =============================================================================
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"""
WHAT YOU LEARNED:
  1. How to prepare custom training data
  2. LoRA hyperparameters: r, alpha, dropout, target_modules
  3. How different configs affect training

YOUR MODEL:
  Dataset: {SELECTED_DATASET} ({len(training_data)} examples)
  Config: {SELECTED_CONFIG} (r={config['r']}, alpha={config['lora_alpha']})
  Final loss: {loss_history[-1]:.4f}
  Saved to: {save_path}

TRY EXPERIMENTING:
  1. Change SELECTED_DATASET to "pirate" or "technical"
  2. Change SELECTED_CONFIG to "minimal", "aggressive", or "maximum"
  3. Add your own training data to the DATASETS dictionary
  4. Adjust EPOCHS and LEARNING_RATE

TO LOAD YOUR MODEL:
  model = GPT2LMHeadModel.from_pretrained("{save_path}")
  tokenizer = GPT2Tokenizer.from_pretrained("{save_path}")
""")
