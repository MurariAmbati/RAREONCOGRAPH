#!/usr/bin/env python3
"""
CLI script to train the GNN transfer-learning model.

Supports three training phases: self-supervised pretraining on the full
graph, supervised fine-tuning on labeled rare-cancer data, and few-shot
adaptation for ultra-rare cancers with minimal examples.

Usage:
    python -m scripts.train_model --phase pretrain --config config/pretrain.yaml
    python -m scripts.train_model --phase finetune --resume checkpoints/pretrain_best.pt
    python -m scripts.train_model --phase fewshot --gpu 0 --wandb
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="train_model",
        description="Train the RareOncoGraph GNN transfer-learning model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Training phases:\n"
            "  pretrain  – Self-supervised pretraining (node masking + contrastive)\n"
            "  finetune  – Supervised fine-tuning on labeled rare-cancer data\n"
            "  fewshot   – Few-shot prototypical adaptation for ultra-rare cancers\n"
        ),
    )
    parser.add_argument(
        "--phase", required=True,
        choices=["pretrain", "finetune", "fewshot"],
        help="Training phase to execute.",
    )
    parser.add_argument(
        "--config", type=Path,
        help="Path to YAML/JSON training configuration file.",
    )
    parser.add_argument(
        "--resume", type=Path,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--gpu", type=int, default=None,
        help="GPU device index (default: auto-detect).",
    )
    parser.add_argument(
        "--device", default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device override (default: auto).",
    )
    parser.add_argument(
        "--wandb", action="store_true",
        help="Enable Weights & Biases experiment tracking.",
    )
    parser.add_argument(
        "--wandb-project", default="rareoncograph",
        help="W&B project name (default: rareoncograph).",
    )
    parser.add_argument(
        "--wandb-run-name", default=None,
        help="W&B run name (default: auto-generated).",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch size.",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate.",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=Path("checkpoints/"),
        help="Directory to save checkpoints (default: checkpoints/).",
    )
    parser.add_argument(
        "--save-every", type=int, default=10,
        help="Save checkpoint every N epochs (default: 10).",
    )
    parser.add_argument(
        "--eval-every", type=int, default=5,
        help="Evaluate on validation set every N epochs (default: 5).",
    )
    parser.add_argument(
        "--patience", type=int, default=None,
        help="Early stopping patience (epochs without improvement).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4,
        help="DataLoader worker count (default: 4).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="train_model")


def _load_config(config_path: Path | None) -> dict:
    """Load training configuration from YAML or JSON file."""
    if config_path is None:
        return {}
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    suffix = config_path.suffix.lower()
    with open(config_path, "r", encoding="utf-8") as fh:
        if suffix in (".yaml", ".yml"):
            import yaml
            return yaml.safe_load(fh) or {}
        elif suffix == ".json":
            return json.load(fh)
        else:
            raise ValueError(f"Unsupported config format: {suffix}")


def _resolve_device(args: argparse.Namespace) -> str:
    """Determine the compute device."""
    import torch

    if args.gpu is not None:
        return f"cuda:{args.gpu}"
    if args.device != "auto":
        return args.device
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_wandb(args: argparse.Namespace, config: dict, device: str) -> None:
    """Initialize Weights & Biases tracking."""
    import wandb

    run_name = args.wandb_run_name or f"{args.phase}_{time.strftime('%Y%m%d_%H%M%S')}"
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config={
            "phase": args.phase,
            "device": device,
            "seed": args.seed,
            **config,
        },
    )


async def _run_pretrain(config: dict, device: str, args: argparse.Namespace) -> dict:
    """Self-supervised pretraining on the full heterogeneous graph."""
    from rareoncograph.transfer.pretraining import PretrainingPipeline

    pipeline = PretrainingPipeline(device=device, checkpoint_dir=args.checkpoint_dir)

    train_config = {
        "mask_rate": config.get("mask_rate", 0.15),
        "contrastive_temperature": config.get("contrastive_temperature", 0.07),
        "epochs": args.epochs or config.get("epochs", 100),
        "batch_size": args.batch_size or config.get("batch_size", 64),
        "learning_rate": args.lr or config.get("learning_rate", 1e-3),
        "weight_decay": config.get("weight_decay", 1e-5),
        "warmup_steps": config.get("warmup_steps", 1000),
        "patience": args.patience or config.get("patience", 15),
        "save_every": args.save_every,
        "eval_every": args.eval_every,
        "num_workers": args.num_workers,
        "resume_from": str(args.resume) if args.resume else None,
    }
    return await pipeline.train(train_config)


async def _run_finetune(config: dict, device: str, args: argparse.Namespace) -> dict:
    """Supervised fine-tuning on labeled rare-cancer data."""
    from rareoncograph.transfer.training import FineTuningPipeline

    pipeline = FineTuningPipeline(device=device, checkpoint_dir=args.checkpoint_dir)

    train_config = {
        "epochs": args.epochs or config.get("epochs", 50),
        "batch_size": args.batch_size or config.get("batch_size", 32),
        "learning_rate": args.lr or config.get("learning_rate", 5e-4),
        "weight_decay": config.get("weight_decay", 1e-5),
        "patience": args.patience or config.get("patience", 10),
        "save_every": args.save_every,
        "eval_every": args.eval_every,
        "num_workers": args.num_workers,
        "pretrained_checkpoint": str(args.resume) if args.resume else None,
        "label_smoothing": config.get("label_smoothing", 0.1),
        "class_weights": config.get("class_weights", "balanced"),
    }
    return await pipeline.train(train_config)


async def _run_fewshot(config: dict, device: str, args: argparse.Namespace) -> dict:
    """Few-shot prototypical adaptation for ultra-rare cancers."""
    from rareoncograph.transfer.training import FewShotPipeline

    pipeline = FewShotPipeline(device=device, checkpoint_dir=args.checkpoint_dir)

    train_config = {
        "n_prototypes": config.get("n_prototypes", 5),
        "adapter_dim": config.get("adapter_dim", 64),
        "n_way": config.get("n_way", 5),
        "n_shot": config.get("n_shot", 5),
        "n_query": config.get("n_query", 15),
        "meta_lr": args.lr or config.get("meta_lr", 1e-3),
        "inner_lr": config.get("inner_lr", 1e-2),
        "episodes": args.epochs or config.get("episodes", 1000),
        "eval_every": args.eval_every,
        "patience": args.patience or config.get("patience", 20),
        "base_checkpoint": str(args.resume) if args.resume else None,
        "num_workers": args.num_workers,
    }
    return await pipeline.train(train_config)


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("train_model")
    config = _load_config(args.config)
    device = _resolve_device(args)

    logger.info("Training phase=%s, device=%s, seed=%d", args.phase, device, args.seed)

    if args.dry_run:
        print(f"  [dry-run] Phase: {args.phase}")
        print(f"  [dry-run] Device: {device}")
        print(f"  [dry-run] Config: {config}")
        if args.resume:
            print(f"  [dry-run] Resume from: {args.resume}")
        return 0

    _set_seed(args.seed)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.wandb:
        _init_wandb(args, config, device)

    phase_runners = {
        "pretrain": _run_pretrain,
        "finetune": _run_finetune,
        "fewshot":  _run_fewshot,
    }
    runner = phase_runners[args.phase]

    try:
        results = await runner(config, device, args)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return 130
    except Exception as exc:
        logger.error("Training failed: %s", exc, exc_info=True)
        return 1

    # Save final results
    results_path = args.checkpoint_dir / f"{args.phase}_results.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)

    if args.wandb:
        import wandb
        wandb.finish()

    # Summary
    print("\n" + "=" * 60)
    print(f"Training Complete: {args.phase}")
    print("=" * 60)
    print(f"  Device         : {device}")
    print(f"  Epochs run     : {results.get('epochs_completed', '?')}")
    print(f"  Best epoch     : {results.get('best_epoch', '?')}")
    print(f"  Best val loss  : {results.get('best_val_loss', '?'):.4f}"
          if isinstance(results.get('best_val_loss'), (int, float)) else
          f"  Best val loss  : {results.get('best_val_loss', '?')}")
    for key in ("accuracy", "auroc", "f1_macro", "recall_at_5"):
        if key in results:
            print(f"  {key:14s} : {results[key]:.4f}")
    print(f"  Results saved  : {results_path}")
    print("=" * 60)

    return 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("train_model").info("Finished in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
