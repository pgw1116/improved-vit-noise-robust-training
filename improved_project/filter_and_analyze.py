import argparse
import copy
import csv
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from model import build_vit_model
from train import evaluate_model, train_with_validation


@dataclass
class FilterSelection:
    progress_tag: str
    threshold: float
    loss_quantile: float
    kept_indices: List[int]
    kept_ratio: float
    csv_path: str
    dataset_dir: Optional[str]
    verification_json: Optional[str]
    summary_csv: Optional[str]
    retrain_val_acc: Optional[float] = None
    retrain_test_acc: Optional[float] = None
    retrain_checkpoint: Optional[str] = None


def _atomic_write_text(path: str, text: str):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp_path, path)


def _read_confidence_csv(csv_path: str) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append({
                    "dataset_index": int(row["dataset_index"]),
                    "label": int(row["label"]),
                    "pred": int(row["pred"]),
                    "top1_prob": float(row["top1_prob"]),
                    "true_prob": float(row.get("true_prob", row["top1_prob"])),
                    "loss": float(row["loss"]),
                })
            except (KeyError, ValueError) as err:
                raise ValueError(f"Malformed confidence CSV {csv_path}: {err}") from err
    return rows


def evaluate_progress_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    val_loader: DataLoader,
    test_loader: DataLoader,
    *,
    criterion: Optional[torch.nn.Module] = None,
    amp_enabled: bool = False,
) -> Tuple[float, float]:
    """
    Load a stored checkpoint into a cloned copy of `model` and evaluate it on
    the provided validation and test loaders. Returns (val_acc, test_acc).
    """
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    eval_model = copy.deepcopy(model)
    missing, unexpected = eval_model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[Filter] Warning: mismatched keys while loading {checkpoint_path}: "
              f"missing={missing}, unexpected={unexpected}")

    val_metrics = evaluate_model(
        eval_model,
        val_loader,
        criterion=criterion,
        amp_enabled=amp_enabled,
    )
    test_metrics = evaluate_model(
        eval_model,
        test_loader,
        criterion=criterion,
        amp_enabled=amp_enabled,
    )
    return float(val_metrics["accuracy"]), float(test_metrics["accuracy"])


def _class_name(dataset: Dataset, label: int) -> str:
    classes = getattr(dataset, "classes", None)
    if classes and 0 <= label < len(classes):
        return str(classes[label])
    return f"class_{label:03d}"


def _select_indices_from_rows(
    rows: Sequence[Dict[str, float]],
    threshold: float,
    loss_quantile: float,
    strategy: str,
) -> Tuple[List[int], Dict[int, int], float]:
    if not rows:
        return [], {}, float("nan")

    losses = np.array([r["loss"] for r in rows], dtype=float)
    q_value = float(np.quantile(losses, loss_quantile))
    kept_indices: List[int] = []
    per_class_counts: Dict[int, int] = {}

    strategy = (strategy or "agree_lowloss").lower()
    for row in rows:
        passes_threshold = False
        if strategy == "agree_lowloss":
            passes_threshold = (row["pred"] == row["label"] and row["top1_prob"] >= threshold)
        elif strategy == "trueprob_lowloss":
            passes_threshold = row.get("true_prob", row["top1_prob"]) >= threshold
        elif strategy == "pure_conf":
            passes_threshold = row["top1_prob"] >= threshold
        else:
            raise ValueError(f"Unknown filtering strategy: {strategy}")

        if passes_threshold and row["loss"] <= q_value:
            idx = int(row["dataset_index"])
            kept_indices.append(idx)
            label = int(row["label"])
            per_class_counts[label] = per_class_counts.get(label, 0) + 1

    return kept_indices, per_class_counts, q_value


def _resolve_base_dataset(dataset: Dataset) -> Tuple[Dataset, List[int]]:
    base = dataset
    indices = list(range(len(dataset)))
    while isinstance(base, Subset):
        subset_indices = list(base.indices)
        indices = [subset_indices[i] for i in indices]
        base = base.dataset
    return base, indices


def _materialize_split(
    dataset: Dataset,
    indices: Sequence[int],
    split_dir: Path,
) -> int:
    if not indices:
        return 0
    split_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    saved = 0
    for dataset_idx in indices:
        label = None
        if hasattr(dataset, "get_label"):
            try:
                label = int(dataset.get_label(dataset_idx))
            except Exception:
                label = None
        if label is None and hasattr(dataset, "targets"):
            try:
                label = int(dataset.targets[dataset_idx])
            except Exception:
                label = None
        if label is None and hasattr(dataset, "samples"):
            try:
                label = int(dataset.samples[dataset_idx][1])
            except Exception:
                label = None
        if label is None:
            sample = dataset[dataset_idx]
            label = sample[1] if isinstance(sample, tuple) else 0
        class_dir = split_dir / _class_name(dataset, label)
        class_dir.mkdir(parents=True, exist_ok=True)
        target_path = class_dir / f"{dataset_idx:08d}.png"
        if hasattr(dataset, "_get_path_at_index"):
            try:
                source_path = dataset._get_path_at_index(dataset_idx)
                if os.path.exists(source_path):
                    shutil.copy2(source_path, target_path)
                    saved += 1
                    continue
            except Exception:
                pass
        if hasattr(dataset, "samples"):
            try:
                source_path = dataset.samples[dataset_idx][0]
                if os.path.exists(source_path):
                    shutil.copy2(source_path, target_path)
                    saved += 1
                    continue
            except Exception:
                pass
        if hasattr(dataset, "load_raw_image"):
            try:
                image = dataset.load_raw_image(dataset_idx)
            except NotImplementedError:
                image = None
        else:
            image = None
        if image is None:
            sample = dataset[dataset_idx]
            image = sample[0]
            if torch.is_tensor(image):
                image = image.detach().cpu().clamp(0, 1)
                image = (image * 255).to(torch.uint8)
                image = image.permute(1, 2, 0).numpy()
                image = Image.fromarray(image)
        image.save(target_path)
        saved += 1
    return saved


def materialize_ultralytics_dataset(
    train_dataset: Dataset,
    selected_indices: Sequence[int],
    val_dataset: Dataset,
    test_dataset: Dataset,
    output_root: str,
) -> Optional[str]:
    if not selected_indices:
        return None

    output_path = Path(output_root)
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    test_dir = output_path / "test"

    _materialize_split(train_dataset, selected_indices, train_dir)
    val_base, val_indices = _resolve_base_dataset(val_dataset)
    _materialize_split(val_base, val_indices, val_dir)
    test_base, test_indices = _resolve_base_dataset(test_dataset)
    _materialize_split(test_base, test_indices, test_dir)

    summary = {
        "train_samples": len(selected_indices),
        "val_samples": len(val_indices),
        "test_samples": len(test_indices),
    }
    _atomic_write_text(str(output_path / "summary.json"), json.dumps(summary, indent=2))
    return str(output_path)


def _evaluate_accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(inputs)
            preds = logits.argmax(dim=1)
            total += targets.size(0)
            correct += (preds == targets).sum().item()
    return correct / max(1, total)


def filter_and_retrain_improved(
    model: torch.nn.Module,
    full_train_dataset: Dataset,
    val_dataset: Dataset,
    val_loader: DataLoader,
    test_dataset: Dataset,
    test_loader: DataLoader,
    confidence_csv: str,
    progress_tag: str,
    checkpoint_dir: str,
    out_root: str,
    threshold: float,
    loss_quantile: float,
    batch_size: int,
    retrain_epochs: int,
    learning_rate: float,
    strategy: str,
    num_workers: int,
    num_labels: int,
    use_pretrained: bool,
    drop_path_rate: float,
    pretrained_source: str,
    optimizer_name: str,
    weight_decay: float,
    scheduler_type: str,
    warmup_epochs: int,
    use_amp: Optional[bool],
    label_smoothing: float,
    mixup_alpha: float,
    cutmix_alpha: float,
    run_retrain: bool,
) -> FilterSelection:
    rows = _read_confidence_csv(confidence_csv)
    selected_indices, per_class_counts, q_value = _select_indices_from_rows(
        rows,
        threshold=threshold,
        loss_quantile=loss_quantile,
        strategy=strategy,
    )
    total_count = len(full_train_dataset)
    kept_ratio = (len(selected_indices) / max(1, total_count))

    if not selected_indices:
        print(f"[Filter] WARNING: selection empty for threshold={threshold}. Skipping dataset export and retrain.")
        return FilterSelection(
            progress_tag=progress_tag,
            threshold=threshold,
            loss_quantile=loss_quantile,
            kept_indices=[],
            kept_ratio=0.0,
            csv_path=str(confidence_csv),
            dataset_dir=None,
            verification_json=None,
            summary_csv=None,
        )

    verification = {
        "progress_tag": progress_tag,
        "threshold": threshold,
        "loss_quantile": loss_quantile,
        "quantile_value": q_value,
        "kept_ratio": kept_ratio,
        "kept_total": len(selected_indices),
        "per_class_counts": {int(k): int(v) for k, v in per_class_counts.items()},
    }
    verification_path = os.path.join(checkpoint_dir, f"{progress_tag}_thr{threshold:.2f}_verification.json")
    _atomic_write_text(verification_path, json.dumps(verification, indent=2))

    dataset_dir = os.path.join(out_root, f"{progress_tag}_thr{threshold:.2f}")
    materialize_ultralytics_dataset(
        train_dataset=full_train_dataset,
        selected_indices=selected_indices,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        output_root=dataset_dir,
    )

    summary_csv_path = os.path.join(checkpoint_dir, f"{progress_tag}_thr{threshold:.2f}_summary.csv")
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "kept_count"])
        for cls, count in sorted(per_class_counts.items()):
            writer.writerow([cls, count])

    retrain_val_acc = None
    retrain_test_acc = None
    retrain_checkpoint = None
    if run_retrain:
        subset = Subset(full_train_dataset, selected_indices)
        retrain_loader = DataLoader(
            subset,
            batch_size=min(batch_size, len(subset)),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        retrain_model = build_vit_model(
            num_labels=num_labels,
            pretrained=use_pretrained,
            drop_path_rate=drop_path_rate,
            pretrained_source=pretrained_source,
        ).to(device)
        retrain_prefix = f"{progress_tag}_thr{threshold:.2f}_"
        retrain_checkpoint_dir = os.path.join(checkpoint_dir, "retrain")
        os.makedirs(retrain_checkpoint_dir, exist_ok=True)
        retrain_val_acc, _ = train_with_validation(
            retrain_model,
            retrain_loader,
            val_loader,
            retrain_epochs,
            retrain_prefix,
            learning_rate,
            retrain_checkpoint_dir,
            save_every_n=max(1, math.ceil(retrain_epochs / 3)),
            save_best_only=True,
            save_last_n=1,
            resume_checkpoint=None,
            target_accuracy=None,
            early_stop_patience=None,
            use_amp=use_amp,
            optimizer_name=optimizer_name,
            weight_decay=weight_decay,
            scheduler_type=scheduler_type,
            warmup_epochs=warmup_epochs,
            label_smoothing=label_smoothing,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            progress_config=None,
        )
        retrain_checkpoint = os.path.join(retrain_checkpoint_dir, f"{retrain_prefix}best_checkpoint.pt")
        retrain_test_acc = _evaluate_accuracy(retrain_model, test_loader, device)
        if device.type == "cuda":
            retrain_model.to("cpu")
            torch.cuda.empty_cache()

    return FilterSelection(
        progress_tag=progress_tag,
        threshold=threshold,
        loss_quantile=loss_quantile,
        kept_indices=selected_indices,
        kept_ratio=kept_ratio,
        csv_path=str(confidence_csv),
        dataset_dir=dataset_dir,
        verification_json=verification_path,
        summary_csv=summary_csv_path,
        retrain_val_acc=retrain_val_acc,
        retrain_test_acc=retrain_test_acc,
        retrain_checkpoint=retrain_checkpoint,
    )


def parse_progress_list(progress_list: Optional[str], prefix: str = "") -> List[str]:
    if not progress_list:
        return []
    tags: List[str] = []
    for token in progress_list.split(","):
        token = token.strip()
        if not token:
            continue
        if prefix:
            tags.append(f"{prefix}{token}")
        else:
            tags.append(token)
    return tags


def discover_progress_csvs(confidence_root: str, progress_tags: Sequence[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for csv_file in sorted(Path(confidence_root).glob("*.csv")):
        tag = csv_file.stem
        if progress_tags and tag not in progress_tags:
            continue
        mapping[tag] = str(csv_file)
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Filtering and dataset materialization utility.")
    parser.add_argument("--confidence_dir", type=str, required=True, help="Directory containing confidence CSV files.")
    parser.add_argument("--progress_tags", type=str, default=None, help="Comma-separated list of progress tags (e.g., ep70,ep80).")
    parser.add_argument("--progress_epochs", type=str, default=None, help="Comma-separated list of training epochs (e.g., 70,80,90).")
    parser.add_argument("--thresholds", type=str, default="0.6,0.7,0.8")
    parser.add_argument("--loss_quantile", type=float, default=0.95)
    parser.add_argument("--out_root", type=str, required=True, help="Output root for filtered datasets.")
    args = parser.parse_args()

    progress_tags = parse_progress_list(args.progress_tags)
    epoch_tags = parse_progress_list(args.progress_epochs, prefix="ep")
    progress_tags.extend(tag for tag in epoch_tags if tag not in progress_tags)
    csv_map = discover_progress_csvs(args.confidence_dir, progress_tags)
    if not csv_map:
        raise FileNotFoundError("No confidence CSV files matched the requested tags.")

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    if not thresholds:
        raise ValueError("No thresholds provided.")

    report_lines = []
    for tag, csv_path in csv_map.items():
        rows = _read_confidence_csv(csv_path)
        for thresh in thresholds:
            selected, _, q = _select_indices_from_rows(rows, thresh, args.loss_quantile)
            kept_ratio = len(selected) / max(1, len(rows))
            report_lines.append([tag, thresh, args.loss_quantile, q, len(selected), kept_ratio])

    output_csv = os.path.join(args.out_root, "filter_report.csv")
    os.makedirs(args.out_root, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["progress_tag", "threshold", "loss_quantile", "quantile_value", "kept_samples", "kept_ratio"])
        writer.writerows(report_lines)
    print(f"Wrote filter report to {output_csv}")


if __name__ == "__main__":
    main()
