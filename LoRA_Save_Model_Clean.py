"""
LoRA Fine-Tuning Tutorial - Clean Version
==========================================

This script demonstrates Parameter-Efficient Fine-Tuning (PEFT) using LoRA.

WHAT IS HAPPENING:
1. Load a pre-trained GPT-2 model (124M parameters)
2. Freeze ALL original weights (they won't change)
3. Add tiny LoRA adapter layers (~295K trainable params = 0.24%)
4. Train ONLY the LoRA layers on our custom data
5. Merge LoRA weights back into the model
6. Save the final optimized model
"""

import os
import logging

# Suppress noisy output from libraries
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.getLogger("transformers").setLevel(logging.ERROR)

import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import get_peft_model, LoraConfig, TaskType

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_DIR = "/Users/tilak/my_lora_models"
MODEL_PATH = "./base_model_original"
EPOCHS = 10
LEARNING_RATE = 1e-4

# =============================================================================
# STEP 1: LOAD THE BASE MODEL
# =============================================================================
print("=" * 60)
print("STEP 1: LOAD BASE MODEL")
print("=" * 60)
print(f"Loading from: {MODEL_PATH}")

model = GPT2LMHeadModel.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

total_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded: {total_params:,} total parameters")
print()

# =============================================================================
# STEP 2: ADD LoRA ADAPTERS
# =============================================================================
print("=" * 60)
print("STEP 2: ADD LoRA ADAPTERS")
print("=" * 60)
print("""
HOW LoRA WORKS:
- Original weight matrix W has shape [768 x 768] = 589,824 params
- LoRA adds two small matrices: A [768 x 8] and B [8 x 768]
- Total LoRA params: 768*8 + 8*768 = 12,288 (98% smaller!)
- During inference: W_new = W + (B @ A) * scaling_factor
""")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                      # Rank of LoRA matrices (smaller = fewer params)
    lora_alpha=32,            # Scaling factor
    lora_dropout=0.1,         # Dropout for regularization
    target_modules=["c_attn"] # Which layers to apply LoRA to
)

model = get_peft_model(model, lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = total_params - trainable
print(f"Frozen parameters:    {frozen:,} (NOT trained)")
print(f"Trainable parameters: {trainable:,} (LoRA layers only)")
print(f"Trainable percentage: {100 * trainable / total_params:.2f}%")
print()

# =============================================================================
# STEP 3: TRAINING
# =============================================================================
print("=" * 60)
print("STEP 3: TRAINING")
print("=" * 60)
print("""
WHAT HAPPENS DURING TRAINING:
- Model reads each training text
- Predicts the next word at each position
- Compares prediction to actual next word (calculates "loss")
- Adjusts ONLY LoRA weights to reduce loss
- Lower loss = model is learning the patterns
""")

training_texts = [
    "The weather today is absolutely wonderful and I feel great!",
    "Programming is fun and exciting, I love solving problems!",
    "Learning new things makes me happy and motivated!",
    "Every day is a new opportunity to grow and improve!",
    "Positive thinking leads to positive outcomes!",
]

print(f"Training data: {len(training_texts)} positive sentiment examples")
print(f"Epochs: {EPOCHS} (each epoch = 1 pass through all data)")
print()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE
)

model.train()
print("Training progress:")
print("-" * 40)

for epoch in range(EPOCHS):
    total_loss = 0
    for text in training_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        outputs = model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(training_texts)
    bar = "█" * int(20 * (epoch + 1) / EPOCHS)
    print(f"  Epoch {epoch + 1:2d}/{EPOCHS} [{bar:<20}] Loss: {avg_loss:.4f}")

print("-" * 40)
print("Training complete!")
print()

# =============================================================================
# STEP 4: MERGE AND SAVE
# =============================================================================
print("=" * 60)
print("STEP 4: MERGE LoRA INTO BASE MODEL & SAVE")
print("=" * 60)
print("""
WHAT IS MERGING:
- LoRA kept base weights frozen, trained separate small matrices
- Merging combines: W_final = W_original + LoRA_weights
- Result: A single model file with improved weights
- No longer needs PEFT library to load!
""")

# Merge LoRA weights into base model
merged_model = model.merge_and_unload()

# Save to new directory
merged_path = os.path.join(OUTPUT_DIR, "merged_full_model_v3")
merged_model.save_pretrained(merged_path)
tokenizer.save_pretrained(merged_path)

merged_size = sum(
    os.path.getsize(os.path.join(merged_path, f)) 
    for f in os.listdir(merged_path) 
    if os.path.isfile(os.path.join(merged_path, f))
)
print(f"Saved to: {merged_path}")
print(f"Size: {merged_size / 1e6:.1f} MB")
print()

# =============================================================================
# STEP 5: TEST THE MODEL
# =============================================================================
print("=" * 60)
print("STEP 5: TEST THE FINE-TUNED MODEL")
print("=" * 60)

loaded_model = GPT2LMHeadModel.from_pretrained(merged_path, local_files_only=True)
loaded_tokenizer = GPT2Tokenizer.from_pretrained(merged_path, local_files_only=True)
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
        attention_mask=inputs.attention_mask
    )

generated = loaded_tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Prompt: '{prompt}'")
print(f"Output: {generated}")
print()

# =============================================================================
# SUMMARY
# =============================================================================
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"""
WHAT WE DID:
  1. Loaded GPT-2 ({total_params:,} params)
  2. Added LoRA adapters ({trainable:,} trainable params)
  3. Trained for {EPOCHS} epochs on {len(training_texts)} examples
  4. Merged LoRA into base model
  5. Saved standalone model to: {merged_path}

TO USE YOUR MODEL:
  from transformers import GPT2LMHeadModel, GPT2Tokenizer
  model = GPT2LMHeadModel.from_pretrained("{merged_path}")
  tokenizer = GPT2Tokenizer.from_pretrained("{merged_path}")

Done!
""")
