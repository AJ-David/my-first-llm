# Small GPT Language Model (PyTorch)

A decoder-only GPT language model built from scratch in PyTorch and trained on the Tiny Shakespeare dataset with a character-level tokenizer.

## Project Structure

- `tokenizer.py` — Character-level tokenizer (`CharTokenizer`) with vocabulary serialization.
- `model.py` — Decoder-only Transformer (`GPT`, `GPTConfig`, `Block`, `CausalSelfAttention`, `MLP`) with multi-head causal self-attention (~10.77M parameters with default settings).
- `train.py` — Downloads Tiny Shakespeare, trains the model with `AdamW` + cosine learning rate schedule, prints train/validation loss, and saves the best checkpoint.
- `generate.py` — Loads a saved checkpoint and generates text from a prompt.
- `requirements.txt` — Python dependencies.

## Model Architecture (Default Config)

- **Tokenizer:** Character-level (`vocab_size = 65` on Tiny Shakespeare)
- **Context length (`block_size`):** `256`
- **Layers (`n_layer`):** `6`
- **Attention heads (`n_head`):** `6`
- **Embedding size (`n_embd`):** `384` (`head_dim = 64`)
- **Parameters:** ~10.77M (with weight tying between token embeddings and output head)

## Setup

Install Python 3.10+ and PyTorch (with CUDA support if you have an NVIDIA GPU):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Training

Run training with default settings (automatically downloads Tiny Shakespeare to `data/tiny_shakespeare.txt`, uses GPU if available else CPU, and saves the best checkpoint to `checkpoints/ckpt.pt`):

```bash
python train.py
```

Useful options:

```bash
# Quick test run on CPU
python train.py --max-steps 200 --eval-interval 50 --eval-iters 10 --batch-size 16

# Custom training run
python train.py --max-steps 5000 --batch-size 64 --lr 3e-4 --checkpoint checkpoints/ckpt.pt
```

## Text Generation

Generate text from the saved checkpoint:

```bash
python generate.py --prompt "ROMEO:" --max-new-tokens 500
```

Additional generation options:

```bash
python generate.py --checkpoint checkpoints/ckpt.pt --prompt "To be, or not to be" --max-new-tokens 400 --temperature 0.8 --top-k 40 --seed 42
```

Set `--temperature 0` for deterministic greedy decoding.
