# LoRA Fine-Tuning Tutorials

Learn Parameter-Efficient Fine-Tuning (PEFT) with LoRA and QLoRA through hands-on tutorials.

## What is LoRA?

**LoRA (Low-Rank Adaptation)** allows you to fine-tune large language models by training only ~0.2% of parameters, making it:
- **Memory efficient** – Train on consumer GPUs
- **Fast** – 10x faster than full fine-tuning
- **Portable** – Adapter weights are only ~1MB

## Tutorials

| File | Description |
|------|-------------|
| `LoRA_Save_Model.py` | Basic LoRA training workflow |
| `LoRA_Save_Model_Clean.py` | Clean version with detailed explanations |
| `LoRA_Custom_Dataset.py` | Train on custom data + hyperparameter guide |
| `QLoRA_Tutorial.py` | 4-bit quantized LoRA (for large models) |
| `LoRA_Tutorial.py` | Comprehensive LoRA explanation |

## Quick Start

```bash
# Install dependencies
pip install torch transformers peft

# Run basic tutorial
python LoRA_Save_Model_Clean.py

# Train on custom dataset
python LoRA_Custom_Dataset.py
```

## LoRA Hyperparameters

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `r` | Rank of LoRA matrices | 8 (start here) |
| `lora_alpha` | Scaling factor | 32 |
| `lora_dropout` | Regularization | 0.1 |
| `target_modules` | Layers to adapt | `["c_attn"]` for GPT-2 |

## Project Structure

```
my_lora_models/
├── *.py                    # Tutorial scripts
├── base_model_original/    # GPT-2 base model (not in repo)
├── lora_adapter_only/      # Trained LoRA adapter (~1MB)
└── merged_full_model*/     # Merged models (not in repo)
```

## Requirements

- Python 3.8+
- PyTorch
- Transformers
- PEFT

For QLoRA (optional):
- NVIDIA GPU with CUDA
- bitsandbytes

## License

MIT
