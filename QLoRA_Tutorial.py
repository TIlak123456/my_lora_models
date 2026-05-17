"""
QLoRA Tutorial - Quantized Low-Rank Adaptation
===============================================

QLoRA = LoRA + 4-bit Quantization

WHY QLoRA?
- Fine-tune a 7B parameter model on a single 8GB GPU
- Fine-tune a 65B parameter model on a single 48GB GPU
- Almost no quality loss compared to full fine-tuning

HOW IT WORKS:
1. Load base model in 4-bit precision (75% memory savings)
2. Add LoRA adapters in 16-bit (trainable)
3. Train only the LoRA weights
4. Merge and optionally save in higher precision

REQUIREMENTS:
- Linux with NVIDIA GPU (CUDA)
- pip install bitsandbytes accelerate

NOTE: This script may not work on macOS due to bitsandbytes limitations.
"""

import os
import warnings
warnings.filterwarnings("ignore")

# Check if we can use QLoRA
def check_qlora_support():
    print("=" * 60)
    print("CHECKING QLoRA REQUIREMENTS")
    print("=" * 60)
    
    # Check CUDA
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Check bitsandbytes
    try:
        import bitsandbytes as bnb
        print(f"bitsandbytes: installed ✓")
        bnb_ok = True
    except ImportError:
        print(f"bitsandbytes: NOT installed ✗")
        print("  Install with: pip install bitsandbytes")
        bnb_ok = False
    
    # Check accelerate
    try:
        import accelerate
        print(f"accelerate: installed ✓")
        acc_ok = True
    except ImportError:
        print(f"accelerate: NOT installed ✗")
        print("  Install with: pip install accelerate")
        acc_ok = False
    
    print()
    return cuda_available and bnb_ok and acc_ok


def explain_quantization():
    """Explain what quantization does"""
    print("=" * 60)
    print("WHAT IS QUANTIZATION?")
    print("=" * 60)
    print("""
Quantization reduces the precision of model weights to save memory.

PRECISION LEVELS:
─────────────────────────────────────────────────────────────
  Precision   │ Bits │ Memory per param │ Example: 7B model
─────────────────────────────────────────────────────────────
  FP32        │  32  │  4 bytes         │  28 GB
  FP16        │  16  │  2 bytes         │  14 GB
  INT8        │   8  │  1 byte          │   7 GB
  INT4 (NF4)  │   4  │  0.5 bytes       │   3.5 GB  ← QLoRA
─────────────────────────────────────────────────────────────

QLoRA INNOVATIONS:
1. NF4 (4-bit NormalFloat): Special 4-bit format optimized for 
   neural network weights (better than naive INT4)

2. Double Quantization: Quantizes the quantization constants too,
   saving additional memory

3. Paged Optimizers: Handles GPU memory spikes during training
""")


def explain_qlora_vs_lora():
    """Compare LoRA and QLoRA"""
    print("=" * 60)
    print("LoRA vs QLoRA COMPARISON")
    print("=" * 60)
    print("""
┌─────────────────────────────────────────────────────────────┐
│                        LoRA                                 │
├─────────────────────────────────────────────────────────────┤
│  Base Model: FP32 (full precision, frozen)                  │
│  LoRA Adapters: FP32 (trainable)                            │
│                                                             │
│  Memory for LLaMA-7B: ~28 GB                                │
│  Requires: 1x A100 (40GB) or similar                        │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                       QLoRA                                 │
├─────────────────────────────────────────────────────────────┤
│  Base Model: NF4 (4-bit quantized, frozen)                  │
│  LoRA Adapters: FP16 (trainable, dequantized for compute)   │
│                                                             │
│  Memory for LLaMA-7B: ~4 GB                                 │
│  Requires: RTX 3060 (12GB) or similar                       │
└─────────────────────────────────────────────────────────────┘

KEY INSIGHT:
- During forward pass: 4-bit weights are dequantized to 16-bit
- Gradients flow through LoRA adapters (16-bit)
- Base model weights stay frozen in 4-bit
- Result: Same quality as LoRA, 75% less memory
""")


def show_qlora_code():
    """Show the actual QLoRA implementation code"""
    print("=" * 60)
    print("QLoRA CODE EXAMPLE")
    print("=" * 60)
    print('''
# This is the code you would run on a Linux machine with NVIDIA GPU:

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
import torch

# Step 1: Configure 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,              # Load model in 4-bit
    bnb_4bit_quant_type="nf4",      # Use NormalFloat4 format
    bnb_4bit_compute_dtype=torch.float16,  # Compute in FP16
    bnb_4bit_use_double_quant=True  # Double quantization
)

# Step 2: Load model in 4-bit
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",     # Any HuggingFace model
    quantization_config=bnb_config,
    device_map="auto"               # Automatically place on GPU
)

# Step 3: Prepare for k-bit training (handles gradient checkpointing)
model = prepare_model_for_kbit_training(model)

# Step 4: Add LoRA adapters (same as regular LoRA)
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]  # Target attention layers
)

model = get_peft_model(model, lora_config)

# Step 5: Train as usual
# ... training loop ...

# Step 6: Save adapter (or merge)
model.save_pretrained("my_qlora_adapter")
''')


def show_memory_comparison():
    """Show memory savings with QLoRA"""
    print("=" * 60)
    print("MEMORY COMPARISON")
    print("=" * 60)
    print("""
Model Size    │ Full FT  │ LoRA (FP16) │ QLoRA (4-bit)
──────────────┼──────────┼─────────────┼──────────────
GPT-2 (124M)  │  0.5 GB  │   0.5 GB    │   0.15 GB
LLaMA-7B      │  28 GB   │   14 GB     │   4 GB
LLaMA-13B    │  52 GB   │   26 GB     │   8 GB
LLaMA-65B    │  260 GB  │   130 GB    │   40 GB

With QLoRA, you can fine-tune:
- 7B models on RTX 3060 (12GB)
- 13B models on RTX 3090 (24GB)
- 65B models on A100 (80GB)
""")


def simulate_qlora_on_gpt2():
    """Demonstrate the concept using GPT-2 (works without bitsandbytes)"""
    print("=" * 60)
    print("SIMULATED QLoRA DEMO (using GPT-2)")
    print("=" * 60)
    print("""
Since QLoRA requires CUDA + bitsandbytes, here's a simulation
showing the memory difference conceptually:
""")
    
    import torch
    from transformers import GPT2LMHeadModel
    
    # Load model normally
    print("Loading GPT-2 in FP32...")
    model_fp32 = GPT2LMHeadModel.from_pretrained(
        "./base_model_original", 
        local_files_only=True
    )
    
    # Calculate sizes
    fp32_params = sum(p.numel() for p in model_fp32.parameters())
    fp32_size = sum(p.numel() * p.element_size() for p in model_fp32.parameters())
    
    print(f"  Parameters: {fp32_params:,}")
    print(f"  FP32 size: {fp32_size / 1e6:.1f} MB")
    print(f"  FP16 size: {fp32_size / 2 / 1e6:.1f} MB (half precision)")
    print(f"  INT8 size: {fp32_size / 4 / 1e6:.1f} MB (8-bit)")
    print(f"  INT4 size: {fp32_size / 8 / 1e6:.1f} MB (4-bit) ← QLoRA")
    
    del model_fp32
    print()


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                         QLoRA TUTORIAL                                       ║
║              Quantized Low-Rank Adaptation for Large Models                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
    
    # Check requirements
    can_run_qlora = check_qlora_support()
    
    # Educational content (always runs)
    explain_quantization()
    explain_qlora_vs_lora()
    show_memory_comparison()
    show_qlora_code()
    
    # Demo with GPT-2
    simulate_qlora_on_gpt2()
    
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if can_run_qlora:
        print("""
✓ Your system supports QLoRA!
  You can fine-tune large models (7B+) on your GPU.
  
  Try modifying this script to load a larger model with:
    quantization_config=bnb_config
""")
    else:
        print("""
✗ QLoRA requires:
  1. Linux OS (or WSL2 on Windows)
  2. NVIDIA GPU with CUDA
  3. pip install bitsandbytes accelerate

For now, you can use regular LoRA (which works on CPU/Mac).
QLoRA is most useful for models 7B+ parameters.

For GPT-2 (124M params), regular LoRA is sufficient since
the model already fits in memory easily.
""")
    
    print("""
WHEN TO USE EACH:
─────────────────
• LoRA:   Small models (< 1B params), any hardware
• QLoRA:  Large models (7B+), limited GPU memory
""")
