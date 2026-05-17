"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     Save LoRA-Optimized Model: Download → Train → Merge → Save               ║
╚══════════════════════════════════════════════════════════════════════════════╝

This script shows how to:
1. Load a model
2. Apply LoRA adapters
3. Train on custom data
4. MERGE LoRA into base weights
5. Save as a new standalone model

The saved model can be loaded WITHOUT needing LoRA/PEFT libraries!
"""

import os
import ssl
import certifi

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
os.environ["SSL_CERT_FILE"] = certifi.where()

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import get_peft_model, LoraConfig, TaskType
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION - Change these paths as needed!
# =============================================================================
OUTPUT_DIR = "/Users/tilak/my_lora_models"  # Where to save everything
MODEL_NAME = "./base_model_original"         # Use local model (no download)

print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     Save LoRA-Optimized Model: Download → Train → Merge → Save               ║
╚══════════════════════════════════════════════════════════════════════════════╝

Output directory: {OUTPUT_DIR}
Base model: {MODEL_NAME}
""")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# STEP 1: Load Base Model and Save a Copy
# =============================================================================
print("┌──────────────────────────────────────────────────────────────────────────────┐")
print("│ STEP 1: LOAD BASE MODEL AND SAVE ORIGINAL                                    │")
print("└──────────────────────────────────────────────────────────────────────────────┘")

print(f"  Loading {MODEL_NAME}...")
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

print(f"  ✅ Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

# Save the original base model to project folder
base_model_path = os.path.join(OUTPUT_DIR, "base_model_original")
print(f"  Saving original base model to: {base_model_path}")
model.save_pretrained(base_model_path)
tokenizer.save_pretrained(base_model_path)
base_size = sum(os.path.getsize(os.path.join(base_model_path, f)) 
                for f in os.listdir(base_model_path) if os.path.isfile(os.path.join(base_model_path, f)))
print(f"  ✅ Original base model saved: {base_size / 1e6:.1f} MB")

# =============================================================================
# STEP 2: Apply LoRA
# =============================================================================
print("\n┌──────────────────────────────────────────────────────────────────────────────┐")
print("│ STEP 2: APPLY LoRA ADAPTERS                                                  │")
print("└──────────────────────────────────────────────────────────────────────────────┘")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["c_attn"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =============================================================================
# STEP 3: Train (Simple Example)
# =============================================================================
print("\n┌──────────────────────────────────────────────────────────────────────────────┐")
print("│ STEP 3: TRAIN WITH LoRA                                                      │")
print("└──────────────────────────────────────────────────────────────────────────────┘")

# Simple training example - teaching the model a specific style
training_texts = [
    "The weather today is absolutely wonderful and I feel great!",
    "Programming is fun and exciting, I love solving problems!",
    "Learning new things makes me happy and motivated!",
    "Every day is a new opportunity to grow and improve!",
    "Positive thinking leads to positive outcomes!",
]

print("  Training on sample positive texts...")

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-4
)

model.train()
for epoch in range(10):
    total_loss = 0
    for text in training_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        outputs = model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"    Epoch {epoch + 1}: Loss = {total_loss / len(training_texts):.4f}")

print("  ✅ Training complete!")

# =============================================================================
# STEP 4: Save Options
# =============================================================================
print("\n┌──────────────────────────────────────────────────────────────────────────────┐")
print("│ STEP 4: SAVE OPTIONS                                                         │")
print("└──────────────────────────────────────────────────────────────────────────────┘")

# Option A: Save ONLY the LoRA adapter (tiny, requires base model + PEFT to load)
adapter_path = os.path.join(OUTPUT_DIR, "lora_adapter_only")
model.save_pretrained(adapter_path)
adapter_size = sum(os.path.getsize(os.path.join(adapter_path, f)) 
                   for f in os.listdir(adapter_path) if os.path.isfile(os.path.join(adapter_path, f)))
print(f"""
  OPTION A: LoRA Adapter Only
  ───────────────────────────
  Path: {adapter_path}
  Size: {adapter_size / 1024:.1f} KB
  
  To load later:
    from peft import PeftModel
    base = GPT2LMHeadModel.from_pretrained("./base_model_original")
    model = PeftModel.from_pretrained(base, "{adapter_path}")
""")

# Option B: MERGE LoRA into base model and save as standalone
print("  Merging LoRA weights into base model...")
merged_model = model.merge_and_unload()  # This merges LoRA into the base weights!

merged_path = os.path.join(OUTPUT_DIR, "merged_full_model_v2")
merged_model.save_pretrained(merged_path)
tokenizer.save_pretrained(merged_path)

merged_size = sum(os.path.getsize(os.path.join(merged_path, f)) 
                  for f in os.listdir(merged_path) if os.path.isfile(os.path.join(merged_path, f)))
print(f"""
  OPTION B: Merged Full Model (Standalone)
  ────────────────────────────────────────
  Path: {merged_path}
  Size: {merged_size / 1e6:.1f} MB
  
  To load later (NO PEFT needed!):
    model = GPT2LMHeadModel.from_pretrained("{merged_path}")
    tokenizer = GPT2Tokenizer.from_pretrained("{merged_path}")
""")

# =============================================================================
# STEP 5: Test the Saved Model
# =============================================================================
print("┌──────────────────────────────────────────────────────────────────────────────┐")
print("│ STEP 5: TEST THE SAVED MERGED MODEL                                          │")
print("└──────────────────────────────────────────────────────────────────────────────┘")

# Load the merged model fresh (proving it works standalone)
print("  Loading merged model from disk...")
loaded_model = GPT2LMHeadModel.from_pretrained(merged_path)
loaded_tokenizer = GPT2Tokenizer.from_pretrained(merged_path)

loaded_model.eval()
prompt = "Today I feel"
inputs = loaded_tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = loaded_model.generate(
        inputs.input_ids,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        pad_token_id=loaded_tokenizer.eos_token_id,
    )

generated = loaded_tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"  Prompt: '{prompt}'")
print(f"  Output: {generated}")

# =============================================================================
# SUMMARY
# =============================================================================
print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              SUMMARY                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

Saved files in: {OUTPUT_DIR}

├── base_model_original/   ({base_size / 1e6:.1f} MB)
│   └── Original GPT-2 weights (unchanged)
│
├── lora_adapter_only/     ({adapter_size / 1024:.1f} KB)
│   └── Only LoRA weights, needs base model + PEFT to load
│
└── merged_full_model/     ({merged_size / 1e6:.1f} MB)
    └── Complete standalone model, loads with just transformers

WHEN TO USE EACH:
─────────────────
• Adapter Only: Multiple task adapters, swap at runtime, save storage
• Merged Model:  Production deployment, no PEFT dependency, simpler loading

╔══════════════════════════════════════════════════════════════════════════════╗
║  🎉 Your LoRA-optimized model is saved and ready to use!                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
