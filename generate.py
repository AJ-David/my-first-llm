from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate text from a trained character-level GPT checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/ckpt.pt"),
        help="Path to the saved model checkpoint.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="ROMEO:\n",
        help="Starting text prompt for generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=500,
        help="Number of characters to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (0 for greedy decoding).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Restrict sampling to top-k most likely tokens (0 to disable).",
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
        default=None,
        help="Optional random seed for reproducible generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.checkpoint.exists():
        print(
            f"Checkpoint not found at '{args.checkpoint}'. Run 'python train.py' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = GPTConfig(**checkpoint["config"])
    tokenizer = CharTokenizer.from_dict(checkpoint["tokenizer"])

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if args.prompt:
        prompt_ids = tokenizer.encode(args.prompt)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    else:
        fallback = "\n" if "\n" in tokenizer.stoi else tokenizer.chars[0]
        idx = torch.tensor(
            [[tokenizer.stoi[fallback]]], dtype=torch.long, device=device
        )

    top_k = args.top_k if args.top_k > 0 else None
    output_ids = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
    )
    print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
