# vit_pipeline_refactor/train.py

import csv
import json
import math
import os
from contextlib import nullcontext, contextmanager
from typing import Dict, Optional, Sequence, Any, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import Dataset, Subset, DataLoader
from tqdm import tqdm

from utils import atomic_save


class WarmupCosineScheduler:
    """
    Minimal scheduler supporting linear warmup and cosine decay with checkpointable state.
    """

    def __init__(self, optimizer: optim.Optimizer, num_epochs: int, warmup_epochs: int, scheduler_type: str):
        self.optimizer = optimizer
        self.num_epochs = max(1, int(num_epochs))
        self.warmup_epochs = max(0, min(int(warmup_epochs), self.num_epochs))
        self.scheduler_type = (scheduler_type or "none").lower()
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_epoch = -1

    def _lr_scale(self, epoch_idx: int) -> float:
        if self.scheduler_type != "cosine":
            if self.warmup_epochs == 0:
                return 1.0
            return min(1.0, (epoch_idx + 1) / max(1, self.warmup_epochs))

        if self.warmup_epochs > 0 and epoch_idx < self.warmup_epochs:
            return (epoch_idx + 1) / max(1, self.warmup_epochs)

        effective_epochs = max(1, self.num_epochs - self.warmup_epochs)
        denom = max(1, effective_epochs - 1)
        progress = (epoch_idx - self.warmup_epochs) / denom
        progress = max(0.0, min(1.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def step(self, epoch_idx: int) -> float:
        scale = self._lr_scale(epoch_idx)
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group["lr"] = base_lr * scale
        self.last_epoch = epoch_idx
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> Dict[str, float]:
        return {
            "last_epoch": self.last_epoch,
            "base_lrs": list(self.base_lrs),
            "scheduler_type": self.scheduler_type,
            "num_epochs": self.num_epochs,
            "warmup_epochs": self.warmup_epochs,
        }

    def load_state_dict(self, state: Optional[Dict]):
        if not state:
            return
        self.last_epoch = int(state.get("last_epoch", -1))
        base_lrs = state.get("base_lrs")
        if base_lrs:
            self.base_lrs = list(base_lrs)
        self.scheduler_type = state.get("scheduler_type", self.scheduler_type)
        self.num_epochs = int(state.get("num_epochs", self.num_epochs))
        self.warmup_epochs = int(state.get("warmup_epochs", self.warmup_epochs))
        if self.last_epoch >= 0:
            self.step(self.last_epoch)


def _autocast(enabled: bool):
    """
    Compatibility wrapper for AMP autocast across torch versions.
    """
    if not enabled or not torch.cuda.is_available():
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    from torch.cuda.amp import autocast as cuda_autocast  # type: ignore
    return cuda_autocast(enabled=True)


def _resolve_base_dataset_and_indices(dataset: Dataset) -> Tuple[Dataset, List[int]]:
    """
    Flatten nested Subset wrappers to get the underlying dataset and absolute indices.
    """
    base = dataset
    indices = list(range(len(dataset)))
    while isinstance(base, Subset):
        subset_indices = list(base.indices)
        indices = [subset_indices[i] for i in indices]
        base = base.dataset
    return base, indices


@contextmanager
def _temporary_transform(dataset: Dataset, new_transform):
    """
    Temporarily replace dataset.transform with new_transform (if available).
    """
    if not hasattr(dataset, "transform"):
        yield
        return
    original = dataset.transform
    if new_transform is None:
        yield
        return
    dataset.transform = new_transform
    try:
        yield
    finally:
        dataset.transform = original


class _IndexedDataset(Dataset):
    """
    Dataset wrapper that returns (image, label, index) tuples for confidence export.
    """

    def __init__(self, base_dataset: Dataset, indices: Sequence[int]):
        self.base_dataset = base_dataset
        self.indices: List[int] = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        base_idx = self.indices[idx]
        item = self.base_dataset[base_idx]
        if isinstance(item, tuple):
            image, label = item[:2]
        else:
            raise ValueError("Dataset item must be a tuple (image, label, ...)")
        return image, label, base_idx


def _write_confidence_csv(rows: List[Dict[str, Any]], output_path: str):
    if not rows:
        return
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fieldnames = [
        "epoch",
        "progress_point",
        "dataset_index",
        "image_id",
        "label",
        "pred",
        "top1_prob",
        "true_prob",
        "loss",
    ]
    tmp_path = f"{output_path}.tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, output_path)


def _collect_confidence_snapshot(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    progress_point: float,
    output_dir: Optional[str],
    experiment_id: Optional[str],
    label_smoothing: float,
    amp_enabled: bool,
    batch_size_override: Optional[int] = None,
    num_workers_override: Optional[int] = None,
    pin_memory_override: Optional[bool] = None,
    persistent_workers_override: Optional[bool] = None,
) -> Optional[str]:
    if not output_dir or not experiment_id:
        return None

    base_dataset, base_indices = _resolve_base_dataset_and_indices(train_loader.dataset)
    if not base_indices:
        return None

    batch_size = batch_size_override or getattr(train_loader, "batch_size", 256)
    num_workers = num_workers_override if num_workers_override is not None else getattr(train_loader, "num_workers", 0)
    pin_memory = pin_memory_override if pin_memory_override is not None else getattr(train_loader, "pin_memory", False)
    persistent_workers = persistent_workers_override
    if persistent_workers is None:
        persistent_workers = getattr(train_loader, "persistent_workers", False) and num_workers > 0
    else:
        persistent_workers = bool(persistent_workers) and num_workers > 0

    eval_dataset = _IndexedDataset(base_dataset, base_indices)
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
    confidence_loader = DataLoader(eval_dataset, **loader_kwargs)

    was_training = model.training
    model.eval()

    loss_fn = nn.CrossEntropyLoss(reduction="none", label_smoothing=label_smoothing)
    rows: List[Dict[str, Any]] = []
    eval_transform = getattr(base_dataset, "eval_transform", None)
    identifier_fn = getattr(base_dataset, "get_sample_identifier", None)

    try:
        with _temporary_transform(base_dataset, eval_transform):
            with torch.no_grad():
                for images, labels, absolute_indices in confidence_loader:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    with _autocast(amp_enabled):
                        logits = model(images)
                    probs = torch.softmax(logits, dim=1)
                    top1_prob, preds = probs.max(dim=1)
                    true_prob_tensor = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
                    losses = loss_fn(logits, labels)

                    for idx_tensor, label_tensor, pred_tensor, prob_tensor, true_prob_value, loss_tensor in zip(
                        absolute_indices, labels, preds, top1_prob, true_prob_tensor, losses
                    ):
                        base_idx = int(idx_tensor.cpu().item())
                        label_val = int(label_tensor.cpu().item())
                        pred_val = int(pred_tensor.cpu().item())
                        prob_val = float(prob_tensor.detach().cpu().item())
                        true_prob_val = float(true_prob_value.detach().cpu().item())
                        loss_val = float(loss_tensor.detach().cpu().item())
                        if callable(identifier_fn):
                            try:
                                image_id = str(identifier_fn(base_idx))
                            except Exception:
                                image_id = f"sample_{base_idx}"
                        else:
                            image_id = f"sample_{base_idx}"
                        rows.append({
                            "epoch": int(epoch),
                            "progress_point": float(progress_point),
                            "dataset_index": base_idx,
                            "image_id": image_id,
                            "label": label_val,
                            "pred": pred_val,
                            "top1_prob": prob_val,
                            "true_prob": true_prob_val,
                            "loss": loss_val,
                        })
    finally:
        if was_training:
            model.train()

    if not rows:
        return None

    run_dir = os.path.join(output_dir, experiment_id)
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, f"ep{epoch}.csv")
    _write_confidence_csv(rows, csv_path)
    return csv_path


def _maybe_write_progress_metadata(
    output_dir: Optional[str],
    experiment_id: Optional[str],
    progress_points: Sequence[float],
    metadata: Optional[Dict[str, Any]] = None,
):
    if not output_dir or not experiment_id:
        return
    run_dir = os.path.join(output_dir, experiment_id)
    os.makedirs(run_dir, exist_ok=True)
    meta_path = os.path.join(run_dir, "meta.json")
    if os.path.exists(meta_path):
        return
    payload = {
        "progress_points": [float(p) for p in progress_points],
        "metadata": metadata or {},
    }
    tmp_path = meta_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, meta_path)


@torch.no_grad()
def evaluate_model(model: nn.Module, data_loader, device: Optional[torch.device] = None,
                   criterion: Optional[nn.Module] = None, amp_enabled: bool = False) -> Dict[str, float]:
    """
    Evaluate a model on a DataLoader, returning average loss and accuracy.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    was_training = model.training
    model = model.to(device)
    model.eval()

    criterion = criterion or nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in data_loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with _autocast(amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        total_correct += (preds == targets).sum().item()
        total_samples += targets.size(0)

    avg_loss = total_loss / max(1, len(data_loader))
    accuracy = total_correct / max(1, total_samples)

    if was_training:
        model.train()

    return {"loss": avg_loss, "accuracy": accuracy}


def train_with_validation(model, train_loader, val_loader, num_epochs, prefix, learning_rate, checkpoint_dir,
                          save_every_n=1, save_best_only=False, save_last_n=3, resume_checkpoint=None,
                          target_accuracy=None,
                          early_stop_patience=None, early_stop_metric='val_acc', early_stop_min_delta=0.0,
                          use_amp=None,
                          optimizer_name='adam',
                          weight_decay=0.0,
                          scheduler_type='none',
                          warmup_epochs=0,
                          label_smoothing=0.0,
                          mixup_alpha=0.0,
                          cutmix_alpha=0.0,
                          progress_config: Optional[Dict[str, Any]] = None):
    """
    Train a model with validation and checkpointing.

    Args:
        model: nn.Module
        train_loader: DataLoader
        val_loader: DataLoader
        num_epochs (int): max number of epochs to run
        prefix (str): filename prefix for checkpoints
        learning_rate (float)
        checkpoint_dir (str)
        save_every_n (int): save periodic checkpoints every N epochs (ignored if save_best_only=True)
        save_best_only (bool): only save when validation improves
        save_last_n (int): keep last N periodic checkpoints (handled elsewhere if needed)
        resume_checkpoint (str|None): path to resume from
        target_accuracy (float|None): stop early when val_acc >= this
        early_stop_patience (int|None): stop if no improvement for this many epochs (None disables)
        early_stop_metric (str): 'val_acc' (maximize) or 'val_loss' (minimize)
        early_stop_min_delta (float): minimum change to count as improvement
        use_amp (bool|None): enable torch.cuda.amp autocast if True; defaults to True when CUDA is available
        optimizer_name (str): which optimizer to use ('adam', 'adamw', 'sgd')
        weight_decay (float): weight decay applied to the optimizer
        scheduler_type (str): learning-rate scheduler ('none', 'cosine')
        warmup_epochs (int): number of warmup epochs (linear scale-up); capped by total epochs
        label_smoothing (float): epsilon for cross-entropy label smoothing
        mixup_alpha (float): mixup Beta distribution alpha (<=0 disables)
        cutmix_alpha (float): cutmix Beta distribution alpha (<=0 disables)
        progress_config (dict|None): Optional configuration for progress checkpoints and confidence logging.
            Expected keys:
              - points: sequence of floats in [0,1] indicating fractions of total epochs
              - confidence_root: base directory for CSV outputs (runs/confidence/…)
              - experiment_id: unique identifier for this run (used in output paths)
              - seed: global seed for bookkeeping (optional)
              - num_workers / pin_memory / persistent_workers / batch_size: overrides for confidence dataloader
              - metadata: optional dict merged into per-epoch logging (currently unused placeholder)

    Returns:
        (best_val_acc, history)
        history: dict with keys 'epoch','train_loss','val_loss','val_acc'
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(checkpoint_dir, exist_ok=True)
    model.to(device)

    label_smoothing = float(label_smoothing or 0.0)
    if label_smoothing < 0.0:
        label_smoothing = 0.0
    if label_smoothing >= 1.0:
        label_smoothing = 0.999
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    mixup_alpha = float(mixup_alpha or 0.0)
    cutmix_alpha = float(cutmix_alpha or 0.0)
    mixup_alpha = max(0.0, mixup_alpha)
    cutmix_alpha = max(0.0, cutmix_alpha)
    mixup_active = mixup_alpha > 0.0
    cutmix_active = cutmix_alpha > 0.0

    def _rand_bbox(size, lam):
        """Sample a random bounding box for CutMix."""
        _, _, H, W = size
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)

        cx = torch.randint(W, (1,), device=device).item()
        cy = torch.randint(H, (1,), device=device).item()

        x1 = max(cx - cut_w // 2, 0)
        y1 = max(cy - cut_h // 2, 0)
        x2 = min(cx + cut_w // 2, W)
        y2 = min(cy + cut_h // 2, H)
        return x1, y1, x2, y2

    def _apply_mixup_cutmix(inputs, targets):
        """Apply mixup or cutmix augmentation and return mixed inputs/targets."""
        if inputs.size(0) <= 1 or not (mixup_active or cutmix_active):
            return inputs, targets, targets, 1.0

        if mixup_active and cutmix_active:
            use_cutmix = torch.rand(1, device=inputs.device).item() < 0.5
        else:
            use_cutmix = cutmix_active

        if use_cutmix:
            lam = torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item()
        else:
            lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
        lam = float(max(0.0, min(1.0, lam)))

        perm = torch.randperm(inputs.size(0), device=inputs.device)
        shuffled_inputs = inputs[perm]
        targets_a = targets
        targets_b = targets[perm]

        if use_cutmix:
            inputs = inputs.clone()
            bbx1, bby1, bbx2, bby2 = _rand_bbox(inputs.size(), lam)
            inputs[:, :, bby1:bby2, bbx1:bbx2] = shuffled_inputs[:, :, bby1:bby2, bbx1:bbx2]
            box_area = (bbx2 - bbx1) * (bby2 - bby1)
            total_area = max(1, inputs.size(-1) * inputs.size(-2))
            lam = 1.0 - box_area / total_area
        else:
            inputs = lam * inputs + (1.0 - lam) * shuffled_inputs

        return inputs, targets_a, targets_b, lam

    progress_cfg = progress_config or {}
    raw_points = progress_cfg.get("points") or []
    normalized_points = []
    for p in raw_points:
        try:
            fp = float(p)
        except (TypeError, ValueError):
            continue
        fp = max(0.0, min(1.0, fp))
        if fp > 0.0:
            normalized_points.append(fp)
    progress_points = sorted(set(normalized_points))
    progress_triggered = set()
    confidence_root = progress_cfg.get("confidence_root")
    experiment_id = progress_cfg.get("experiment_id")
    progress_metadata = progress_cfg.get("metadata")
    confidence_overrides = {
        "batch_size_override": progress_cfg.get("batch_size"),
        "num_workers_override": progress_cfg.get("num_workers"),
        "pin_memory_override": progress_cfg.get("pin_memory"),
        "persistent_workers_override": progress_cfg.get("persistent_workers"),
    }

    scheduler_type = (scheduler_type or 'none').lower()
    opt_name = optimizer_name.lower()
    if opt_name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    warmup_epochs = max(0, min(int(warmup_epochs), int(num_epochs)))
    lr_scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        num_epochs=num_epochs,
        warmup_epochs=warmup_epochs,
        scheduler_type=scheduler_type,
    )

    if use_amp is None:
        use_amp = device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    best_val_acc = 0.0
    history = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
    }
    start_epoch = 1
    epochs_no_improve = 0
    best_metric: Optional[float] = None

    if resume_checkpoint is not None and os.path.exists(resume_checkpoint):
        checkpoint = torch.load(resume_checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler_state = checkpoint.get('scheduler_state_dict')
        if scheduler_state:
            lr_scheduler.load_state_dict(scheduler_state)
        if scaler.is_enabled() and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        start_epoch = checkpoint.get('epoch', 0) + 1
        prev_hist = checkpoint.get('history')
        if isinstance(prev_hist, dict):
            history = {k: list(v) for k, v in prev_hist.items()}
        for key in ('epoch', 'train_loss', 'val_loss', 'val_acc'):
            history.setdefault(key, [])
        epochs_no_improve = int(checkpoint.get('epochs_no_improve', epochs_no_improve))
        best_metric = checkpoint.get('best_metric', best_metric)
        ckpt_points = checkpoint.get('progress_points')
        if ckpt_points and not progress_points:
            progress_points = sorted(set(float(p) for p in ckpt_points if p is not None))
        triggered_from_ckpt = checkpoint.get('progress_points_triggered')
        if triggered_from_ckpt:
            progress_triggered.update(float(p) for p in triggered_from_ckpt)
        print(f"Resumed from checkpoint {resume_checkpoint} at epoch {start_epoch}")

    history.setdefault('progress_events', [])

    if early_stop_metric not in ('val_acc', 'val_loss'):
        raise ValueError(f"Unsupported early_stop_metric: {early_stop_metric}")
    _mode = 'max' if early_stop_metric == 'val_acc' else 'min'
    if best_metric is None:
        if _mode == 'max':
            best_metric = -float('inf')
            existing = history.get('val_acc', [])
            if existing:
                best_metric = max(existing)
        else:
            best_metric = float('inf')
            existing = history.get('val_loss', [])
            if existing:
                best_metric = min(existing)
    has_early_stop = early_stop_patience is not None and early_stop_patience > 0

    def _build_checkpoint(epoch_idx: int, avg_val_loss: float, avg_train_loss: float) -> Dict:
        payload = {
            'epoch': epoch_idx,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': lr_scheduler.state_dict() if lr_scheduler is not None else None,
            'best_val_acc': best_val_acc,
            'history': history,
            'val_loss': avg_val_loss,
            'train_loss': avg_train_loss,
            'amp_enabled': scaler.is_enabled(),
            'optimizer_name': optimizer_name,
            'scheduler_type': scheduler_type,
            'warmup_epochs': warmup_epochs,
            'label_smoothing': label_smoothing,
            'mixup_alpha': mixup_alpha,
            'cutmix_alpha': cutmix_alpha,
            'best_metric': best_metric,
            'epochs_no_improve': epochs_no_improve,
            'early_stop_metric': early_stop_metric,
            'early_stop_min_delta': early_stop_min_delta,
            'progress_points': list(progress_points),
            'progress_points_triggered': sorted(progress_triggered),
        }
        if scaler.is_enabled():
            payload['scaler_state_dict'] = scaler.state_dict()
        return payload

    def _save_checkpoint(path: str, epoch_idx: int, avg_val_loss: float, avg_train_loss: float) -> None:
        atomic_save(_build_checkpoint(epoch_idx, avg_val_loss, avg_train_loss), path)

    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)
        current_lr = lr_scheduler.step(epoch - 1)
        loop.set_postfix_str(f"lr={current_lr:.2e}")
        for inputs, targets in loop:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if mixup_active or cutmix_active:
                inputs, targets_a, targets_b, lam = _apply_mixup_cutmix(inputs, targets)
            else:
                targets_a, targets_b, lam = targets, targets, 1.0

            with _autocast(scaler.is_enabled()):
                outputs = model(inputs)
                if lam < 1.0 or (mixup_active or cutmix_active):
                    loss = lam * criterion(outputs, targets_a) + (1.0 - lam) * criterion(outputs, targets_b)
                else:
                    loss = criterion(outputs, targets_a)
            loss_value = float(loss.item())

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss_value
        avg_train_loss = running_loss / max(1, len(train_loader))

        val_metrics = evaluate_model(
            model,
            val_loader,
            device=device,
            criterion=criterion,
            amp_enabled=scaler.is_enabled(),
        )
        avg_val_loss = float(val_metrics["loss"])
        val_acc = float(val_metrics["accuracy"])

        history['epoch'].append(epoch)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.4f}, LR={current_lr:.2e}")

        progress_fraction = epoch / float(max(1, num_epochs))
        triggered_now = [p for p in progress_points if p not in progress_triggered and progress_fraction >= (p - 1e-8)]
        for point in triggered_now:
            progress_triggered.add(point)
            checkpoint_name = os.path.join(checkpoint_dir, f"{prefix}progress_{int(round(point * 100))}_epoch{epoch}.pt")
            csv_path = None
            try:
                _save_checkpoint(checkpoint_name, epoch, avg_val_loss, avg_train_loss)
                _maybe_write_progress_metadata(confidence_root, experiment_id, progress_points, progress_metadata)
                csv_path = _collect_confidence_snapshot(
                    model=model,
                    train_loader=train_loader,
                    device=device,
                    epoch=epoch,
                    progress_point=point,
                    output_dir=confidence_root,
                    experiment_id=experiment_id,
                    label_smoothing=label_smoothing,
                    amp_enabled=scaler.is_enabled(),
                    **confidence_overrides,
                )
                print(f"[Progress] Saved progress checkpoint at {point*100:.1f}% -> {checkpoint_name}")
                if csv_path:
                    print(f"[Progress] Confidence CSV -> {csv_path}")
            except Exception as progress_err:
                print(f"[Progress-Warn] Failed to record progress point {point:.3f}: {progress_err}")
            history.setdefault('progress_events', []).append({
                "epoch": epoch,
                "progress_point": float(point),
                "checkpoint": checkpoint_name,
                "confidence_csv": csv_path,
            })

        improved_now = val_acc > best_val_acc
        if improved_now:
            best_val_acc = val_acc

        if save_best_only:
            if improved_now:
                save_path = os.path.join(checkpoint_dir, f"{prefix}best_checkpoint.pt")
                _save_checkpoint(save_path, epoch, avg_val_loss, avg_train_loss)
        else:
            if epoch % max(1, int(save_every_n)) == 0:
                save_path = os.path.join(checkpoint_dir, f"{prefix}checkpoint_epoch{epoch}.pt")
                _save_checkpoint(save_path, epoch, avg_val_loss, avg_train_loss)

        current_metric = val_acc if early_stop_metric == 'val_acc' else avg_val_loss
        if _mode == 'max':
            metric_improved = current_metric > best_metric + early_stop_min_delta
        else:
            metric_improved = current_metric < best_metric - early_stop_min_delta
        if metric_improved:
            best_metric = current_metric
            epochs_no_improve = 0
        elif has_early_stop:
            epochs_no_improve += 1
            print(f"[EarlyStop] No improvement on {early_stop_metric} for {epochs_no_improve}/{early_stop_patience} epochs.")
            if epochs_no_improve >= early_stop_patience:
                print(f"[EarlyStop] Stopping early at epoch {epoch}: best {early_stop_metric}={best_metric:.4f}")
                break

        if target_accuracy is not None and val_acc >= target_accuracy:
            print(f"[Target] Validation accuracy {val_acc:.4f} reached target {target_accuracy:.4f} at epoch {epoch}. Stopping.")
            break

    return best_val_acc, history
