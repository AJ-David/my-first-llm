from __future__ import annotations

import argparse
import math
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small character-level GPT model on Tiny Shakespeare."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/tiny_shakespeare.txt"),
        help="Path to store/load the Tiny Shakespeare dataset.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/ckpt.pt"),
        help="Path to save the model checkpoint.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
        help="Total number of training iterations.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="Context window length in characters.",
    )
    parser.add_argument(
        "--n-layer",
        type=int,
        default=6,
        help="Number of Transformer decoder blocks.",
    )
    parser.add_argument(
        "--n-head",
        type=int,
        default=6,
        help="Number of attention heads per block.",
    )
    parser.add_argument(
        "--n-embd",
        type=int,
        default=384,
        help="Embedding dimension.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout probability.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Peak learning rate for AdamW.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=3e-5,
        help="Minimum learning rate after cosine decay.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Linear warmup steps.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="Weight decay for AdamW.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient norm clipping threshold (0 to disable).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Print training loss every N steps.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=250,
        help="Evaluate on train/val splits and checkpoint every N steps.",
    )
    parser.add_argument(
        "--eval-iters",
        type=int,
        default=50,
        help="Number of batches to average for loss evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('cuda' or 'cpu'). Defaults to GPU if available.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def download_tiny_shakespeare(data_path: Path) -> str:
    """Download Tiny Shakespeare if not already cached locally and return its text."""
    if not data_path.exists() or data_path.stat().st_size == 0:
        data_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Tiny Shakespeare dataset to {data_path}...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, data_path)
        print("Download complete.")
    return data_path.read_text(encoding="utf-8")


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random mini-batch of inputs x and next-token targets y."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    splits: dict[str, torch.Tensor],
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute average loss on train and validation splits."""
    model.eval()
    results: dict[str, float] = {}
    for split_name, split_data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        results[split_name] = losses.mean().item()
    model.train()
    return results


def get_lr(
    step: int, max_steps: int, lr: float, min_lr: float, warmup_steps: int
) -> float:
    """Linear warmup followed by cosine learning rate decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def configure_optimizer(
    model: GPT, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    """Create AdamW optimizer with weight decay applied only to 2D+ tensors."""
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


def save_checkpoint(
    checkpoint_path: Path,
    model: GPT,
    optimizer: torch.optim.AdamW,
    config: GPTConfig,
    tokenizer: CharTokenizer,
    step: int,
    best_val_loss: float,
) -> None:
    """Save model, optimizer, config, and tokenizer state to disk."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "tokenizer": tokenizer.to_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
        },
        checkpoint_path,
    )


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    text = download_tiny_shakespeare(args.data_path)
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    split_idx = int(0.9 * len(data))
    splits = {
        "train": data[:split_idx],
        "val": data[split_idx:],
    }
    print(
        f"Dataset loaded: {len(data):,} characters "
        f"(train={len(splits['train']):,}, val={len(splits['val']):,}), "
        f"vocab_size={tokenizer.vocab_size}"
    )

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    print(f"Model initialized: {model.num_parameters():,} parameters")

    optimizer = configure_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(args.max_steps + 1):
        if step % args.eval_interval == 0 or step == args.max_steps:
            losses = estimate_loss(
                model=model,
                splits=splits,
                batch_size=args.batch_size,
                block_size=args.block_size,
                eval_iters=args.eval_iters,
                device=device,
            )
            elapsed = time.time() - start_time
            print(
                f"step {step:5d}/{args.max_steps} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"elapsed {elapsed:.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(
                    checkpoint_path=args.checkpoint,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    tokenizer=tokenizer,
                    step=step,
                    best_val_loss=best_val_loss,
                )
                print(
                    f"  -> Saved checkpoint to {args.checkpoint} "
                    f"(best val loss: {best_val_loss:.4f})"
                )

        if step == args.max_steps:
            break

        lr = get_lr(
            step=step,
            max_steps=args.max_steps,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = get_batch(splits["train"], args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step > 0 and step % args.log_interval == 0 and step % args.eval_interval != 0:
            print(f"step {step:5d}/{args.max_steps} | loss {loss.item():.4f} | lr {lr:.2e}")

    print(f"Training finished. Best checkpoint saved at: {args.checkpoint}")


if __name__ == "__main__":
    main()
