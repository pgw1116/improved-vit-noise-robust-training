#!/usr/bin/env python3
"""Utility script to evaluate a saved ViT checkpoint on validation/test splits."""

import argparse
import os
import sys
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data import get_data_loaders
from model import build_vit_model
from train import evaluate_model
from utils import set_seed

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _infer_num_labels(dataset_name: str, fallback: int) -> int:
    dataset_name = dataset_name.lower()
    if dataset_name == "imagenet":
        return 1000
    if dataset_name == "imagenet100":
        return 100
    if dataset_name == "cifar10":
        return 10
    return fallback


def _build_loaders(args):
    persistent_flag = args.num_workers > 0
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        noise_ratio=args.noise_ratio,
        seed=args.seed,
        randaugment_n=args.randaugment_n,
        randaugment_m=args.randaugment_m,
        noise_mode=args.noise_mode,
        enforce_clean_val=args.enforce_clean_val,
        enforce_clean_test=args.enforce_clean_test,
        split_seed=args.split_seed,
        pin_memory=args.pin_memory,
        persistent_workers=persistent_flag,
        dataset_name=args.dataset,
    )
    if args.dataset in ("imagenet", "imagenet100"):
        data_root = args.dataset_root or ("./imagenet" if args.dataset == "imagenet" else "./imagenet100")
        bundle = get_data_loaders(
            data_root=data_root,
            train_subdir=args.train_subdir,
            val_subdir=args.val_subdir,
            val_labels_txt=args.val_labels_txt,
            num_classes=args.num_classes,
            split_val_for_test=args.split_val_for_test,
            **loader_kwargs,
        )
    else:
        bundle = get_data_loaders(
            root=args.dataset_root or "./data",
            validation_split=args.validation_split,
            **loader_kwargs,
        )
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Evaluate a ViT checkpoint on validation/test splits.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the checkpoint to evaluate.")
    parser.add_argument("--dataset", type=str, default="imagenet", choices=["imagenet", "imagenet100", "cifar10"])
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--train_subdir", type=str, default="train")
    parser.add_argument("--val_subdir", type=str, default="val")
    parser.add_argument("--val_labels_txt", type=str, default=None)
    parser.add_argument("--split_val_for_test", type=float, default=0.0)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--split_file", type=str, default=None,
                        help="Optional path to split JSON file; enforced when provided.")
    parser.add_argument("--validation_split", type=float, default=0.2, help="For CIFAR-10 validation split fraction.")
    parser.add_argument("--noise_ratio", type=float, default=0.0, help="Noise ratio used during training (train split only).")
    parser.add_argument("--noise_mode", type=str, default="mislabel", choices=["mislabel", "aug_noise"])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--pin_memory", dest="pin_memory", action="store_true")
    parser.add_argument("--no-pin_memory", dest="pin_memory", action="store_false")
    parser.add_argument("--randaugment_n", type=int, default=0)
    parser.add_argument("--randaugment_m", type=int, default=9)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--drop_path_rate", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--pretrained", dest="pretrained", action="store_true")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=True)
    parser.add_argument("--pretrained_source", type=str, default="auto", choices=["auto", "timm", "torchvision"])
    parser.add_argument("--amp", dest="force_amp", action="store_true", help="Force enable AMP during evaluation.")
    parser.add_argument("--no-amp", dest="force_no_amp", action="store_true", help="Force disable AMP during evaluation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enforce_clean_val", dest="enforce_clean_val", action="store_true")
    parser.add_argument("--no-enforce_clean_val", dest="enforce_clean_val", action="store_false")
    parser.add_argument("--enforce_clean_test", dest="enforce_clean_test", action="store_true")
    parser.add_argument("--no-enforce_clean_test", dest="enforce_clean_test", action="store_false")
    parser.set_defaults(enforce_clean_val=True, enforce_clean_test=True, pin_memory=True)
    args = parser.parse_args()

    if args.force_amp and args.force_no_amp:
        parser.error("Cannot set both --amp and --no-amp simultaneously.")

    use_amp = None
    if args.force_amp:
        use_amp = True
    elif args.force_no_amp:
        use_amp = False

    set_seed(args.seed)

    bundle = _build_loaders(args)
    full_train_dataset, _, val_loader, test_loader = bundle
    metadata = getattr(bundle, "metadata", {})

    if args.split_file:
        resolved_split = _resolve_path(args.split_file)
        recorded_split = metadata.get("split_file")
        if not recorded_split or not os.path.exists(resolved_split) or not os.path.exists(recorded_split) or not os.path.samefile(resolved_split, recorded_split):
            print("ERROR: Provided split file does not match the dataset metadata.")
            sys.exit(3)

    if args.enforce_clean_val and not metadata.get("enforce_clean_val", True):
        print("ERROR: Validation split contains noise; rerun data prep with --enforce_clean_val.")
        sys.exit(2)
    if args.enforce_clean_test and not metadata.get("enforce_clean_test", True):
        print("ERROR: Test split contains noise; rerun data prep with --enforce_clean_test.")
        sys.exit(2)

    try:
        num_labels = len(getattr(full_train_dataset, "classes"))
    except Exception:
        num_labels = _infer_num_labels(args.dataset, args.num_classes)

    model = build_vit_model(
        num_labels=num_labels,
        pretrained=args.pretrained,
        drop_path_rate=args.drop_path_rate,
        pretrained_source=args.pretrained_source,
    )

    checkpoint_path = _resolve_path(args.checkpoint)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    model.load_state_dict(state_dict)

    amp_flag = use_amp if use_amp is not None else torch.cuda.is_available()
    lbl_smooth = float(max(0.0, min(0.999, args.label_smoothing)))
    criterion = nn.CrossEntropyLoss(label_smoothing=lbl_smooth)

    val_metrics = evaluate_model(model, val_loader, criterion=criterion, amp_enabled=amp_flag)
    test_metrics = evaluate_model(model, test_loader, criterion=criterion, amp_enabled=amp_flag)

    print(f"Val Acc: {val_metrics['accuracy']:.4f}")
    print(f"Test Acc: {test_metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
