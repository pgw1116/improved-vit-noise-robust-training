# vit_pipeline_refactor/main.py
# Orchestrates the full pipeline:
# 1) Full train on dataset (ImageNet/ImageNet100/CIFAR-10)
# 2) Confidence-based filtering + retraining with robust options
# 3) Save per-threshold summary (val/test) for each noise ratio

import argparse
import os
import glob
import csv
import torch
import torch.nn as nn

from data import get_data_loaders
from model import build_vit_model
from train import train_with_validation, evaluate_model
from filter_and_analyze import evaluate_progress_checkpoint, filter_and_retrain_improved
from visualize import plot_confidence_distribution
from utils import cleanup_old_checkpoints, set_seed, experiment_id

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _parse_float_list(s: str):
    """Parses a comma-separated float list string like '0.5,0.6,0.7'."""
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def run_pipeline(args):
    set_seed(args.seed)

    # Resolve checkpoint directory per noise ratio
    if not os.path.isabs(args.checkpoint_dir):
        args.checkpoint_dir = os.path.join(PROJECT_ROOT, args.checkpoint_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    is_imagenet = args.dataset in ("imagenet", "imagenet100")

    def _build_data_loaders(worker_count: int):
        persistent_flag = None
        if worker_count > 0:
            persistent_flag = not args.no_persistent_workers
        else:
            persistent_flag = False
        loader_kwargs = dict(
            batch_size=args.batch_size,
            num_workers=worker_count,
            noise_ratio=args.noise_ratio,
            seed=args.seed,
            randaugment_n=args.randaugment_n,
            randaugment_m=args.randaugment_m,
            noise_mode=args.noise_mode,
            use_trivial_augment=args.use_trivial_augment,
            enforce_clean_val=args.enforce_clean_val,
            enforce_clean_test=args.enforce_clean_test,
            split_seed=args.split_seed,
            pin_memory=args.pin_memory,
            persistent_workers=persistent_flag,
            dataset_name=args.dataset,
        )
        if is_imagenet:
            resolved_root = args.dataset_root or ("./imagenet" if args.dataset == "imagenet" else "./imagenet100")
            return get_data_loaders(
                data_root=resolved_root,
                train_subdir=args.train_subdir,
                val_subdir=args.val_subdir,
                val_labels_txt=args.val_labels_txt,
                num_classes=args.num_classes,
                split_val_for_test=args.split_val_for_test,
                **loader_kwargs,
            )
        return get_data_loaders(
            root=args.dataset_root or "./data",
            validation_split=args.validation_split,
            **loader_kwargs,
        )

    data_bundle = _build_data_loaders(args.num_workers)
    full_train_data, train_loader, val_loader, test_loader = data_bundle
    data_metadata = getattr(data_bundle, "metadata", {})
    if hasattr(full_train_data, "get_noise_statistics"):
        print("Dataset and noise stats:", full_train_data.get_noise_statistics())
    dataset_tag = args.dataset if is_imagenet else "cifar10"
    exp_id = experiment_id(dataset=args.dataset, noise_ratio=args.noise_ratio, seed=args.seed)
    confidence_root = os.path.join(PROJECT_ROOT, "runs", "confidence")
    summary_root = os.path.join(PROJECT_ROOT, "runs", "summary")
    default_filtered_root = os.path.join(PROJECT_ROOT, "runs", "filtered", exp_id)
    filtered_root = args.filtered_out_root or default_filtered_root
    os.makedirs(confidence_root, exist_ok=True)
    os.makedirs(summary_root, exist_ok=True)
    os.makedirs(filtered_root, exist_ok=True)
    progress_points = _parse_float_list(args.save_progress_points) if args.save_progress_points else []

    # Infer number of labels when possible
    try:
        num_labels = len(getattr(full_train_data, "classes"))
    except Exception:
        num_labels = args.num_classes or 1000

    # Build a fresh model for the initial full train (reflect pretrained flags)
    model = build_vit_model(
        num_labels=num_labels,
        pretrained=args.pretrained,
        drop_path_rate=args.drop_path_rate,
        pretrained_source=args.pretrained_source,
    )
    progress_metadata = {
        "dataset": args.dataset,
        "noise_ratio": args.noise_ratio,
        "noise_mode": args.noise_mode,
        "split_seed": args.split_seed,
        "split_file": data_metadata.get("split_file"),
        "train_size": data_metadata.get("train_size"),
        "val_size": data_metadata.get("val_size"),
        "test_size": data_metadata.get("test_size"),
    }
    progress_config = {
        "points": progress_points,
        "confidence_root": confidence_root,
        "experiment_id": exp_id,
        "metadata": progress_metadata,
    }

    # Per-noise subdir and filename prefix
    noise_tag = f"noise_{int(args.noise_ratio * 100)}pct"
    prefix = f"{dataset_tag}_{noise_tag}_"
    noise_ckpt_dir = os.path.join(args.checkpoint_dir, f"{dataset_tag}_{noise_tag}")
    os.makedirs(noise_ckpt_dir, exist_ok=True)

    def _find_existing_checkpoint(prefer_best: bool = True):
        if args.resume_checkpoint:
            resolved = _resolve_path(args.resume_checkpoint)
            if not os.path.exists(resolved):
                raise FileNotFoundError(f"Resume checkpoint not found: {resolved}")
            return resolved

        if prefer_best:
            best_path = os.path.join(noise_ckpt_dir, f"{prefix}best_checkpoint.pt")
            if os.path.exists(best_path):
                return best_path

        patterns = [
            os.path.join(noise_ckpt_dir, f"{prefix}checkpoint_epoch*.pt"),
            os.path.join(noise_ckpt_dir, f"{prefix}initial_checkpoint_epoch*.pt"),
        ]
        for pattern in patterns:
            matches = sorted(glob.glob(pattern))
            if matches:
                return matches[-1]
        return None

    def _load_checkpoint_into_model(model_instance, checkpoint_path: str):
        ckpt_data = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt_data, dict):
            state_dict = ckpt_data.get("model_state_dict") or ckpt_data.get("state_dict")
        else:
            state_dict = ckpt_data
        model_instance.load_state_dict(state_dict)
        return ckpt_data

    noise_log_written = False

    def _export_noise_log(dataset, *, force: bool = False):
        nonlocal noise_log_written
        if noise_log_written and not force:
            return
        try:
            dataset.export_noise_log(
                os.path.join(noise_ckpt_dir, f"{noise_tag}_noise_log.csv"),
                os.path.join(noise_ckpt_dir, f"{noise_tag}_noise_log.json"),
            )
            print(f"Saved noise log to: {os.path.join(noise_ckpt_dir, f'{noise_tag}_noise_log.csv')}")
            noise_log_written = True
        except Exception as e:
            print(f"[Warn] Failed to export noise log: {e}")

    _export_noise_log(full_train_data)

    # Evaluation-only shortcut
    if args.eval_only:
        checkpoint_path = args.checkpoint
        if checkpoint_path:
            checkpoint_path = _resolve_path(checkpoint_path)
        else:
            checkpoint_path = _find_existing_checkpoint(prefer_best=True)
        if not checkpoint_path:
            raise FileNotFoundError("No checkpoint available for evaluation. Provide --resume_checkpoint or ensure checkpoints exist.")
        ckpt_data = _load_checkpoint_into_model(model, checkpoint_path)
        amp_flag = args.use_amp if args.use_amp is not None else torch.cuda.is_available()
        lbl_smooth = float(max(0.0, min(0.999, args.label_smoothing)))
        criterion = nn.CrossEntropyLoss(label_smoothing=lbl_smooth)
        split_loader = val_loader if args.eval_split == "val" else test_loader
        metrics = evaluate_model(
            model,
            split_loader,
            criterion=criterion,
            amp_enabled=amp_flag,
        )
        best_val_acc = ckpt_data.get("best_val_acc")
        print(f"[Eval] Loaded checkpoint: {checkpoint_path}")
        if best_val_acc is not None:
            print(f"[Eval] Checkpoint recorded best Val Acc: {best_val_acc:.4f}")
        print(f"[Eval] {args.eval_split.title()} Loss: {metrics['loss']:.4f}, Acc: {metrics['accuracy']:.4f}")
        return

    train_history = None

    # If skipping training, resume a previous checkpoint. Otherwise, train from scratch.
    if args.skip_training:
        resume_path = _find_existing_checkpoint(prefer_best=True)
        if not resume_path:
            raise FileNotFoundError(f"No checkpoints found within {noise_ckpt_dir}")
        print(f"[Skip] Loading checkpoint: {resume_path}")

        ckpt_data = _load_checkpoint_into_model(model, resume_path)
        best_val_acc = ckpt_data.get("best_val_acc", 0.0) if isinstance(ckpt_data, dict) else 0.0
        if isinstance(ckpt_data, dict):
            train_history = ckpt_data.get("history")
        print(f"Checkpoint loaded. best_val_acc={best_val_acc:.4f}")
    else:
        resume_path = None
        if args.resume_checkpoint:
            resume_path = _resolve_path(args.resume_checkpoint)

        def _is_dataloader_worker_segfault(err: RuntimeError) -> bool:
            message = str(err).lower()
            if "dataloader worker" not in message:
                return False
            return "segmentation fault" in message or "exited unexpectedly" in message

        # Auto target accuracy by noise ratio (optional)
        target_acc = args.target_accuracy
        if args.auto_targets:
            default_targets = {0.1: 0.90, 0.2: 0.80, 0.3: 0.70}
            key = min(default_targets.keys(), key=lambda k: abs(k - args.noise_ratio))
            target_acc = default_targets[key]
            print(f"[Auto target] noise_ratio={args.noise_ratio} -> target_accuracy={target_acc}")

        # Train
        try:
            best_val_acc, train_history = train_with_validation(
                model,
                train_loader,
                val_loader,
                args.epochs,
                prefix + "initial_",
                args.learning_rate,
                noise_ckpt_dir,
                args.save_every_n_epochs,
                args.save_best_only,
                args.save_last_n_epochs,
                resume_path,
                target_accuracy=target_acc,
                early_stop_patience=args.early_stop_patience,
                early_stop_metric=args.early_stop_metric,
                early_stop_min_delta=args.early_stop_min_delta,
                use_amp=args.use_amp,
                optimizer_name=args.optimizer,
                weight_decay=args.weight_decay,
                scheduler_type=args.scheduler,
                warmup_epochs=args.warmup_epochs,
                label_smoothing=args.label_smoothing,
                mixup_alpha=args.mixup_alpha,
                cutmix_alpha=args.cutmix_alpha,
                progress_config=progress_config,
            )
        except RuntimeError as err:
            if args.num_workers > 0 and _is_dataloader_worker_segfault(err):
                print("[Warn] DataLoader worker crashed (segmentation fault). Retrying with num_workers=0.")
                args.num_workers = 0
                data_bundle = _build_data_loaders(args.num_workers)
                full_train_data, train_loader, val_loader, test_loader = data_bundle
                data_metadata = getattr(data_bundle, "metadata", {})
                if hasattr(full_train_data, "get_noise_statistics"):
                    print("Dataset and noise stats:", full_train_data.get_noise_statistics())
                _export_noise_log(full_train_data, force=True)
                model = build_vit_model(
                    num_labels=num_labels,
                    pretrained=args.pretrained,
                    drop_path_rate=args.drop_path_rate,
                    pretrained_source=args.pretrained_source,
                )
                progress_metadata = {
                    "dataset": args.dataset,
                    "noise_ratio": args.noise_ratio,
                    "noise_mode": args.noise_mode,
                    "split_seed": args.split_seed,
                    "split_file": data_metadata.get("split_file"),
                    "train_size": data_metadata.get("train_size"),
                    "val_size": data_metadata.get("val_size"),
                    "test_size": data_metadata.get("test_size"),
                }
                progress_config = {
                    "points": progress_points,
                    "confidence_root": confidence_root,
                    "experiment_id": exp_id,
                    "metadata": progress_metadata,
                }
                if resume_path is None:
                    resume_path = _find_existing_checkpoint(prefer_best=False)
                    if resume_path:
                        print(f"[Retry] Resuming from checkpoint: {resume_path}")
                best_val_acc, train_history = train_with_validation(
                    model,
                    train_loader,
                    val_loader,
                    args.epochs,
                    prefix + "initial_",
                    args.learning_rate,
                    noise_ckpt_dir,
                    args.save_every_n_epochs,
                    args.save_best_only,
                    args.save_last_n_epochs,
                    resume_path,
                    target_accuracy=target_acc,
                    early_stop_patience=args.early_stop_patience,
                    early_stop_metric=args.early_stop_metric,
                    early_stop_min_delta=args.early_stop_min_delta,
                    use_amp=args.use_amp,
                    optimizer_name=args.optimizer,
                    weight_decay=args.weight_decay,
                    scheduler_type=args.scheduler,
                    warmup_epochs=args.warmup_epochs,
                    label_smoothing=args.label_smoothing,
                    mixup_alpha=args.mixup_alpha,
                    cutmix_alpha=args.cutmix_alpha,
                    progress_config=progress_config,
                )
            else:
                raise

    amp_flag = args.use_amp if args.use_amp is not None else torch.cuda.is_available()
    lbl_smooth_eval = float(max(0.0, min(0.999, args.label_smoothing)))
    criterion_eval = nn.CrossEntropyLoss(label_smoothing=lbl_smooth_eval)
    val_metrics = evaluate_model(model, val_loader, criterion=criterion_eval, amp_enabled=amp_flag)
    test_metrics = evaluate_model(model, test_loader, criterion=criterion_eval, amp_enabled=amp_flag)
    baseline_val_acc = float(val_metrics["accuracy"])
    test_acc = float(test_metrics["accuracy"])
    test_loss = float(test_metrics["loss"])
    baseline_test_acc = test_acc

    thresholds = _parse_float_list(args.thresholds)
    summary_rows = []
    if args.run_filtering or args.run_retrain:
        if not thresholds:
            print("[Filter] No thresholds provided; skipping filtering/retrain stage.")
        else:
            retrain_lr = args.retrain_lr if args.retrain_lr is not None else (args.learning_rate / 10.0)
            progress_events = []
            if isinstance(train_history, dict):
                for event in train_history.get("progress_events", []):
                    csv_path = event.get("confidence_csv")
                    if csv_path and os.path.exists(csv_path):
                        tag = os.path.splitext(os.path.basename(csv_path))[0]
                        progress_events.append({
                            "tag": tag,
                            "csv_path": csv_path,
                            "epoch": event.get("epoch"),
                            "progress_point": event.get("progress_point"),
                            "checkpoint": event.get("checkpoint"),
                        })
            exp_conf_dir = os.path.join(confidence_root, exp_id)
            if os.path.isdir(exp_conf_dir):
                from filter_and_analyze import discover_progress_csvs

                discovered = discover_progress_csvs(exp_conf_dir, [])
                for tag, csv_path in discovered.items():
                    if not any(e["tag"] == tag for e in progress_events):
                        progress_events.append({
                            "tag": tag,
                            "csv_path": csv_path,
                            "epoch": None,
                            "progress_point": None,
                            "checkpoint": None,
                        })
            if not progress_events:
                print("[Filter] WARNING: No confidence CSVs found. Skipping filtering stage.")
            else:
                val_dataset = val_loader.dataset
                test_dataset = test_loader.dataset
                for event in progress_events:
                    progress_val_acc = event.get("progress_baseline_val_acc")
                    progress_test_acc = event.get("progress_baseline_test_acc")
                    if progress_val_acc is None or progress_test_acc is None:
                        checkpoint_path = event.get("checkpoint")
                        if checkpoint_path and os.path.exists(checkpoint_path):
                            try:
                                progress_val_acc, progress_test_acc = evaluate_progress_checkpoint(
                                    model=model,
                                    checkpoint_path=checkpoint_path,
                                    val_loader=val_loader,
                                    test_loader=test_loader,
                                    criterion=criterion_eval,
                                    amp_enabled=amp_flag,
                                )
                            except Exception as eval_err:
                                print(f"[Filter] Warning: failed to evaluate progress checkpoint "
                                      f"{checkpoint_path}: {eval_err}")
                                progress_val_acc = baseline_val_acc
                                progress_test_acc = baseline_test_acc
                        else:
                            progress_val_acc = baseline_val_acc
                            progress_test_acc = baseline_test_acc
                        event["progress_baseline_val_acc"] = progress_val_acc
                        event["progress_baseline_test_acc"] = progress_test_acc
                    else:
                        progress_val_acc = event["progress_baseline_val_acc"]
                        progress_test_acc = event["progress_baseline_test_acc"]

                    for conf_threshold in thresholds:
                        print(f"\n=== Filtering progress={event['tag']} threshold={conf_threshold} ===")
                        result = filter_and_retrain_improved(
                            model=model,
                            full_train_dataset=full_train_data,
                            val_dataset=val_dataset,
                            val_loader=val_loader,
                            test_dataset=test_dataset,
                            test_loader=test_loader,
                            confidence_csv=event["csv_path"],
                            progress_tag=event["tag"],
                            checkpoint_dir=noise_ckpt_dir,
                            out_root=filtered_root,
                            threshold=conf_threshold,
                            loss_quantile=args.loss_quantile,
                            batch_size=args.batch_size,
                            retrain_epochs=args.retrain_epochs,
                            learning_rate=retrain_lr,
                            strategy=args.strategy,
                            num_workers=args.num_workers,
                            num_labels=num_labels,
                            use_pretrained=args.pretrained,
                            drop_path_rate=args.drop_path_rate,
                            pretrained_source=args.pretrained_source,
                            optimizer_name=args.optimizer,
                            weight_decay=args.weight_decay,
                            scheduler_type=args.scheduler,
                            warmup_epochs=args.warmup_epochs,
                            use_amp=args.use_amp,
                            label_smoothing=args.label_smoothing,
                            mixup_alpha=args.mixup_alpha,
                            cutmix_alpha=args.cutmix_alpha,
                            run_retrain=args.run_retrain,
                        )
                        summary_rows.append({
                            "dataset": args.dataset,
                            "noise_ratio": args.noise_ratio,
                            "split_seed": args.split_seed,
                            "progress_epoch": event.get("epoch"),
                            "threshold": conf_threshold,
                            "kept_ratio": result.kept_ratio,
                            "baseline_val_acc": progress_val_acc,
                            "baseline_test_acc": progress_test_acc,
                            "test_acc": test_acc,
                            "test_loss": test_loss,
                            "retrain_val_acc": result.retrain_val_acc,
                            "retrain_test_acc": result.retrain_test_acc,
                        })
    else:
        print("[Filter] Filtering/retrain stage disabled. Skipping.")

    if summary_rows:
        summary_path = os.path.join(summary_root, f"{exp_id}.csv")
        fieldnames = [
            "dataset",
            "noise_ratio",
            "split_seed",
            "progress_epoch",
            "threshold",
            "kept_ratio",
            "baseline_val_acc",
            "baseline_test_acc",
            "test_acc",
            "test_loss",
            "retrain_val_acc",
            "retrain_test_acc",
        ]
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary_rows:
                formatted = dict(row)
                if formatted["retrain_val_acc"] is None:
                    formatted["retrain_val_acc"] = ""
                if formatted["retrain_test_acc"] is None:
                    formatted["retrain_test_acc"] = ""
                writer.writerow(formatted)
        print(f"[Summary] Wrote summary metrics to {summary_path}")

    # Plot final confidence distribution on test set
    plot_confidence_distribution(model, test_loader, prefix + "final_", noise_ckpt_dir)

    # Keep only last N initial checkpoints if desired
    if not args.skip_training:
        cleanup_old_checkpoints(noise_ckpt_dir, prefix + "initial_", args.save_last_n_epochs)


def main():
    parser = argparse.ArgumentParser(description="Improved ViT pipeline (ImageNet / CIFAR-10)")

    # Full-train hyperparams
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs for initial full training")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", "--lr", type=float, default=1e-4)
    parser.add_argument("--validation_split", type=float, default=0.2, help="For CIFAR-10 fallback only")
    parser.add_argument("--num_workers", type=int, default=8, help="Set 0 if you hit DataLoader segfaults")
    parser.add_argument("--pin_memory", dest="pin_memory", action="store_true", help="Enable DataLoader pin memory for faster host->device copies.")
    parser.add_argument("--no-pin_memory", dest="pin_memory", action="store_false", help="Disable DataLoader pin memory.")
    parser.add_argument("--no_persistent_workers", action="store_true", help="Disable persistent DataLoader workers even when num_workers>0.")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw", "sgd"],
                        help="Optimizer to use for training")
    parser.add_argument("--weight_decay", type=float, default=0.0,
                        help="Weight decay passed to the optimizer")
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine"],
                        help="Learning rate scheduler")
    parser.add_argument("--warmup_epochs", type=int, default=0, help="Linear warmup epochs before scheduler kicks in")
    parser.add_argument("--amp", dest="enable_amp", action="store_true", help="Force-enable mixed precision (AMP)")
    parser.add_argument("--no-amp", dest="disable_amp", action="store_true", help="Force-disable mixed precision")
    parser.add_argument("--early_stop_patience", type=int, default=None, help="Stop if no improvement for N epochs (None to disable)")
    parser.add_argument("--early_stop_metric", type=str, default="val_acc", choices=["val_acc", "val_loss"], help="Metric to monitor for early stopping")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Minimum change to qualify as an improvement")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing factor for cross-entropy loss")
    parser.add_argument("--mixup_alpha", type=float, default=0.0, help="Mixup alpha; set <=0 to disable")
    parser.add_argument("--cutmix_alpha", type=float, default=0.0, help="CutMix alpha; set <=0 to disable")
    parser.add_argument("--randaugment_n", type=int, default=0, help="Number of RandAugment transforms; 0 disables")
    parser.add_argument("--randaugment_m", type=int, default=9, help="RandAugment magnitude (ignored if n=0)")
    parser.add_argument(
        "--use_trivial_augment",
        action="store_true",
        help="Use torchvision.transforms.TrivialAugmentWide (overrides RandAugment for CIFAR loaders).",
    )
    parser.add_argument("--drop_path_rate", type=float, default=0.0, help="Drop-path (stochastic depth) rate for ViT backbone")
    parser.add_argument("--save_progress_points", type=str, default="0.7,0.8,0.9",
                        help="Comma-separated progress fractions (0-1) for intermediate checkpoints/confidence capture.")

    # Checkpointing
    parser.add_argument("--save_every_n_epochs", type=int, default=10)
    parser.add_argument("--save_best_only", action="store_true")
    parser.add_argument("--save_last_n_epochs", type=int, default=15)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true", help="Load a checkpoint and evaluate without training.")
    parser.add_argument("--eval_split", type=str, default="val", choices=["val", "test"],
                        help="Dataset split to evaluate when --eval_only is set.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Explicit checkpoint path for --eval_only runs.")
    parser.add_argument("--skip_training", action="store_true")

    # Early stop / target accuracy
    parser.add_argument("--target_accuracy", type=float, default=None, help="Stop early when val acc >= this")
    parser.add_argument("--auto_targets", action="store_true",
                        help="Use default targets by noise ratio (0.1->0.9, 0.2->0.8, 0.3->0.7)")

    # Noise config (single value)
    parser.add_argument("--noise_ratio", type=float, default=0.0,
                        help="Label noise ratio applied to TRAIN set (0.0 for clean)")
    parser.add_argument("--noise_mode", type=str, default="mislabel", choices=["mislabel", "aug_noise"],
                        help="Type of noise to inject: label mislabeling or augmentation noise.")
    parser.add_argument("--split_seed", type=int, default=42, help="Seed controlling deterministic train/val/test splits.")
    parser.add_argument("--thresholds", type=str, default="0.6,0.7,0.8",
                        help="Comma-separated confidence thresholds")

    # Retrain config
    parser.add_argument("--retrain_epochs", type=int, default=30, help="Epochs for each retrain")
    parser.add_argument("--retrain_lr", type=float, default=None,
                        help="LR for retrain; if None, uses learning_rate/10")
    parser.add_argument("--strategy", type=str, default="agree_lowloss",
                        choices=["agree_lowloss", "trueprob_lowloss", "pure_conf"],
                        help="Filtering strategy for selecting clean samples")
    parser.add_argument("--loss_quantile", type=float, default=0.95,
                        help="Keep samples whose per-sample loss is <= this quantile")
    parser.add_argument("--run_filtering", action="store_true", help="Run filtering stage using saved confidence snapshots.")
    parser.add_argument("--run_retrain", action="store_true", help="Retrain models on filtered datasets.")

    # Model config (clean toggle + source)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pretrained", dest="pretrained", action="store_true",
                       help="Use pretrained weights")
    group.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                       help="Start from random init")
    parser.set_defaults(pretrained=True)
    parser.set_defaults(pin_memory=True)
    parser.set_defaults(enforce_clean_val=True, enforce_clean_test=True)

    parser.add_argument("--pretrained_source", type=str, default="auto",
                        choices=["auto", "timm", "torchvision"],
                        help="Where to load pretrained weights (if available). "
                             "'auto' tries timm then torchvision.")

    # Dataset config
    parser.add_argument("--dataset", type=str, default="imagenet", choices=["imagenet", "imagenet100", "cifar10"],
                        help="Which dataset loader to use")
    parser.add_argument("--dataset_root", type=str, default=None,
                        help="Root directory of the dataset. For ImageNet, expects train/ and val/ subdirs.")
    parser.add_argument("--train_subdir", type=str, default="train")
    parser.add_argument("--val_subdir", type=str, default="val")
    parser.add_argument("--val_labels_txt", type=str, default=None,
                        help="Optional txt file mapping for flat val/ (filename wnid or wnid per line)")
    parser.add_argument("--split_val_for_test", type=float, default=0.0,
                        help="If >0, split val into (val,test) with this fraction for test")
    parser.add_argument("--num_classes", type=int, default=1000,
                        help="Number of classes (used for noise injection and fallback)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enforce_clean_val", dest="enforce_clean_val", action="store_true",
                        help="Ensure validation split remains clean (no noise injection).")
    parser.add_argument("--no-enforce_clean_val", dest="enforce_clean_val", action="store_false",
                        help="Allow validation split to inherit noise (not recommended).")
    parser.add_argument("--enforce_clean_test", dest="enforce_clean_test", action="store_true",
                        help="Ensure test split remains clean.")
    parser.add_argument("--no-enforce_clean_test", dest="enforce_clean_test", action="store_false",
                        help="Allow test split to inherit noise (not recommended).")
    parser.add_argument("--filtered_out_root", type=str, default=None,
                        help="Root directory to write filtered Ultralytics-compatible datasets.")

    args = parser.parse_args()

    if args.eval_only and args.skip_training:
        parser.error("Cannot combine --eval_only with --skip_training.")

    if args.enable_amp and args.disable_amp:
        parser.error("Cannot set both --amp and --no-amp")

    if args.enable_amp:
        args.use_amp = True
    elif args.disable_amp:
        args.use_amp = False
    else:
        args.use_amp = None

    print(f"\n=== Starting experiment: dataset={args.dataset}, noise_ratio={args.noise_ratio} ===")
    run_pipeline(args)


if __name__ == "__main__":
    main()
