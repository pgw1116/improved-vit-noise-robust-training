# vit_pipeline_refactor/utils.py

import glob
import os
import random
import tempfile
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

def cleanup_old_checkpoints(checkpoint_dir, prefix, keep_last_n=3):
    # Only target periodic checkpoints like "{prefix}checkpoint_epochN.pt"
    pattern = os.path.join(checkpoint_dir, f"{prefix}*checkpoint_epoch*.pt")
    checkpoints = sorted(glob.glob(pattern), key=os.path.getmtime)
    if len(checkpoints) <= keep_last_n:
        return
    to_delete = checkpoints[:-keep_last_n]
    for ckpt in to_delete:
        try:
            os.remove(ckpt)
            print(f"Removed old checkpoint: {ckpt}")
        except Exception as e:
            print(f"Failed to remove {ckpt}: {e}")

def set_seed(seed: int):
    """
    Set seeds across python, numpy, and torch for reproducibility.
    Also forces deterministic cuDNN behavior where possible.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Ensure CuBLAS deterministic workspace is configured before enabling deterministic algorithms.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True)
    except (RuntimeError, AttributeError):
        # Older PyTorch versions may not support deterministic algorithms toggle.
        pass


def atomic_save(obj, path: str):
    """
    Persist PyTorch objects atomically to avoid partially written files.
    """
    if not path:
        raise ValueError("Path must be provided for atomic_save.")
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory or ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except OSError as exc:
        print("Consider increasing save_every_n_epochs or pruning old checkpoints.")
        raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def experiment_id(dataset: str, noise_ratio: float, seed: int) -> str:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    dataset = (dataset or "dataset").replace("/", "-")
    noise_pct = int(round(float(noise_ratio) * 100))
    return f"{timestamp}_{dataset}_noise{noise_pct:02d}_seed{int(seed)}"


# ----------------- Metrics & Confidence utilities -----------------

@torch.no_grad()
def compute_confidence_metrics(model, dataset, batch_size: int = 256, num_workers: int = 0, device=None):
    """
    Compute per-sample metrics on a dataset using a model in eval mode.
    Returns a dict with keys:
      - max_conf: max softmax probability per sample
      - true_prob: probability assigned to the (given) label per sample
      - pred: predicted class index per sample
      - true: given label per sample
      - entropy: predictive distribution entropy per sample (lower => more confident)
      - margin: p_top1 - p_top2 per sample (higher => more confident)
      - loss: per-sample cross-entropy loss w.r.t. given labels
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device).eval()
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    max_conf, true_prob, pred, true, entropy, margin, losses = [], [], [], [], [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        probs = torch.softmax(logits, dim=1)

        # max confidence & pred
        mconf, mpred = probs.max(dim=1)

        # probability for the given label
        tprob = probs.gather(1, labels.view(-1, 1)).squeeze(1)

        # entropy
        safe_probs = probs.clamp_min(1e-12)
        ent = -(safe_probs * safe_probs.log()).sum(dim=1)

        # margin (top1 - top2)
        top2 = torch.topk(probs, k=2, dim=1).values
        marg = top2[:, 0] - top2[:, 1]

        # per-sample CE loss
        ce = F.cross_entropy(logits, labels, reduction='none')

        max_conf.extend(mconf.detach().cpu().tolist())
        true_prob.extend(tprob.detach().cpu().tolist())
        pred.extend(mpred.detach().cpu().tolist())
        true.extend(labels.detach().cpu().tolist())
        entropy.extend(ent.detach().cpu().tolist())
        margin.extend(marg.detach().cpu().tolist())
        losses.extend(ce.detach().cpu().tolist())

    return {
        'max_conf': max_conf,
        'true_prob': true_prob,
        'pred': pred,
        'true': true,
        'entropy': entropy,
        'margin': margin,
        'loss': losses,
    }

@torch.no_grad()
def compute_confidence_scores_and_acc(model, dataset, batch_size: int = 256, num_workers: int = 0, device=None):
    """
    Backward-compatible helper returning (confidence_scores, predicted_classes, accuracy).
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device).eval()
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    confidence_scores = []
    predicted_classes = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        max_confidences, preds = probs.max(dim=1)

        confidence_scores.extend(max_confidences.detach().cpu().tolist())
        predicted_classes.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    accuracy = None
    if len(all_labels) == len(predicted_classes) and len(all_labels) > 0:
        correct = sum(int(p == l) for p, l in zip(predicted_classes, all_labels))
        accuracy = correct / len(all_labels)

    return confidence_scores, predicted_classes, accuracy

@torch.no_grad()
def compute_confidence_scores(model, dataset, batch_size: int = 256, num_workers: int = 0, device=None):
    """
    Computes max softmax confidence and predicted class for each sample.
    Returns (confidence_scores, predicted_classes)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device).eval()
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    confidence_scores = []
    predicted_classes = []

    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        max_confidences, preds = probs.max(dim=1)
        confidence_scores.extend(max_confidences.detach().cpu().tolist())
        predicted_classes.extend(preds.detach().cpu().tolist())

    return confidence_scores, predicted_classes
