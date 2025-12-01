"""Data utilities for reproducible train/val/test splits with optional noise injection.

Label noise = random mislabeling on train only (when noise_mode=mislabel).
Augmentation noise = geometric/photometric perturbations without label change (when noise_mode=aug_noise).
Validation/Test are always clean when --enforce_clean_val/test are set.
"""

# ImageNet loaders + optional label-noise injection + noise tracking/export

import os
import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class LoaderBundle:
    train_dataset: Dataset
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    metadata: Dict[str, Any]

    def __iter__(self):
        yield self.train_dataset
        yield self.train_loader
        yield self.val_loader
        yield self.test_loader


def _resolve_split_path(dataset_name: str, split_seed: int) -> Path:
    split_dir = Path(PROJECT_ROOT) / "checkpoints" / "splits" / dataset_name
    split_dir.mkdir(parents=True, exist_ok=True)
    return split_dir / f"split_seed{split_seed}.json"


def _atomic_json_dump(payload: Dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _stratified_train_val_split(labels: List[int], num_classes: int, val_fraction: float, seed: int):
    """
    Stratified split of indices based on labels.
    Returns (train_indices, val_indices).
    """
    n = len(labels)
    if val_fraction <= 0.0 or n == 0:
        return list(range(n)), []

    rng = random.Random(seed)
    per_class: Dict[int, List[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        per_class[int(lbl)].append(idx)

    train_indices: List[int] = []
    val_indices: List[int] = []

    for cls_idx in range(num_classes):
        cls_list = per_class.get(cls_idx, [])
        if not cls_list:
            continue
        rng.shuffle(cls_list)
        val_count = int(round(val_fraction * len(cls_list)))
        if 0 < val_count >= len(cls_list):
            val_count = len(cls_list) - 1
        val_count = max(0, val_count)
        val_split = cls_list[:val_count]
        train_split = cls_list[val_count:]
        train_indices.extend(train_split)
        val_indices.extend(val_split)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def _load_or_create_cifar_split(
    dataset_name: str,
    split_seed: int,
    labels: List[int],
    num_classes: int,
    val_fraction: float,
    test_size: int,
) -> Dict[str, Any]:
    split_path = _resolve_split_path(dataset_name, split_seed)
    if split_path.exists():
        with open(split_path, "r") as f:
            record = json.load(f)
        requested_fraction = float(val_fraction)
        recorded_fraction = float(record.get("validation_fraction", requested_fraction))
        if abs(recorded_fraction - requested_fraction) > 1e-6:
            raise ValueError(
                f"Existing split file {split_path} was created with validation_fraction={recorded_fraction}, "
                f"but current request uses {requested_fraction}."
            )
        return {
            "path": str(split_path),
            "record": record,
        }

    train_indices, val_indices = _stratified_train_val_split(labels, num_classes, val_fraction, split_seed)
    record = {
        "dataset": dataset_name,
        "split_seed": split_seed,
        "version": 1,
        "validation_fraction": float(val_fraction),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": list(range(test_size)),
    }
    _atomic_json_dump(record, split_path)
    return {
        "path": str(split_path),
        "record": record,
    }


class NoiseTrackingMixin:
    """
    Mixin to track label noise injection on the training set.
    - Keeps a per-index flag (is_corrupted) and the original/perturbed labels.
    - Provides export_noise_log() and get_noise_statistics().
    """

    def _init_noise_buffers(self, num_samples: int):
        self._noise_applied = False
        self._is_corrupted = [False] * num_samples
        self._orig_targets: List[int] = []
        self._perturbed_targets: List[int] = []
        # fill after injection
        self._orig_targets = [None] * num_samples
        self._perturbed_targets = [None] * num_samples
        self.noise_indices: List[int] = []

    def apply_label_noise(
        self,
        noise_ratio: float,
        num_classes: int,
        seed: int = 42,
        indices: Optional[List[int]] = None,
    ):
        """
        Randomly flip labels for a subset of samples of size = noise_ratio * N.
        If `indices` is provided, the noise is applied only to those dataset indices.
        """
        if noise_ratio <= 0.0:
            return

        rng = random.Random(seed)
        n = len(self)
        candidate_indices = list(range(n)) if indices is None else list(indices)
        if not candidate_indices:
            return
        num_noisy = int(round(noise_ratio * len(candidate_indices)))
        num_noisy = max(0, min(len(candidate_indices), num_noisy))
        if num_noisy == 0:
            # still refresh buffers for cleanliness tracking
            if not hasattr(self, "_is_corrupted"):
                self._init_noise_buffers(n)
            for i in range(n):
                orig_y = self._get_target_at_index(i)
                self._orig_targets[i] = int(orig_y)
                self._perturbed_targets[i] = int(orig_y)
                self._is_corrupted[i] = False
            self._noise_applied = False
            self.noise_indices = []
            return
        idxs = list(candidate_indices)
        rng.shuffle(idxs)
        noisy_idxs = set(idxs[:num_noisy])
        self.noise_indices = sorted(list(noisy_idxs))

        # ensure buffers exist
        if not hasattr(self, "_is_corrupted"):
            self._init_noise_buffers(n)

        for i in range(n):
            # read original target
            orig_y = self._get_target_at_index(i)
            self._orig_targets[i] = int(orig_y)

            if i in noisy_idxs:
                # flip to a different class
                new_y = rng.randrange(num_classes)
                while new_y == orig_y:
                    new_y = rng.randrange(num_classes)
                self._set_target_at_index(i, new_y)
                self._perturbed_targets[i] = int(new_y)
                self._is_corrupted[i] = True
            else:
                self._perturbed_targets[i] = int(orig_y)
                self._is_corrupted[i] = False

        self._noise_applied = True

    def get_noise_statistics(self) -> Dict[str, float]:
        if not hasattr(self, "_is_corrupted"):
            return {"corrupted": 0, "total": len(self), "ratio": 0.0}
        total = len(self)
        corrupted = int(sum(1 for x in self._is_corrupted if x))
        ratio = (corrupted / total) if total > 0 else 0.0
        return {"corrupted": corrupted, "total": total, "ratio": ratio}

    def export_noise_log(self, csv_path: str, json_path: Optional[str] = None):
        """
        Save per-sample noise info. CSV columns:
        index, is_corrupted, original_label, perturbed_label, path
        """
        if not hasattr(self, "_is_corrupted"):
            # nothing to export
            return

        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "is_corrupted", "original_label", "perturbed_label", "path"])
            for i in range(len(self)):
                p = self._get_path_at_index(i)
                writer.writerow([
                    i,
                    int(self._is_corrupted[i]),
                    int(self._orig_targets[i]) if self._orig_targets[i] is not None else "",
                    int(self._perturbed_targets[i]) if self._perturbed_targets[i] is not None else "",
                    p,
                ])

        if json_path:
            with open(json_path, "w") as jf:
                json.dump({
                    "stats": self.get_noise_statistics(),
                    "csv": csv_path
                }, jf, indent=2)

    def get_sample_identifier(self, idx: int) -> str:
        """Public helper to expose a stable identifier per sample."""
        if hasattr(self, "_get_path_at_index"):
            try:
                return str(self._get_path_at_index(idx))
            except Exception:
                pass
        return f"sample_{idx}"

    def load_raw_image(self, idx: int) -> Image.Image:
        """
        Load the raw PIL image for a dataset index without any augmentations.
        """
        if hasattr(self, "_get_image_at_index"):
            image = self._get_image_at_index(idx)
            if isinstance(image, Image.Image):
                return image.copy()
        raise NotImplementedError(f"{self.__class__.__name__} does not implement raw image loading.")

    def get_label(self, idx: int) -> int:
        if hasattr(self, "_get_target_at_index"):
            try:
                return int(self._get_target_at_index(idx))
            except Exception:
                pass
        _, target = self[idx]
        return int(target)


class ImageNetTrainDataset(NoiseTrackingMixin, datasets.ImageFolder):
    """
    Train split using ImageFolder (class-per-directory).
    Adds label-noise injection + noise export support.
    """
    def __init__(self, root: str, transform=None):
        super().__init__(root=root, transform=transform)
        self._init_noise_buffers(len(self.samples))

    def _get_target_at_index(self, idx: int) -> int:
        return int(self.samples[idx][1])

    def _set_target_at_index(self, idx: int, new_target: int):
        path, _ = self.samples[idx]
        self.samples[idx] = (path, int(new_target))

    def _get_path_at_index(self, idx: int) -> str:
        return self.samples[idx][0]

    def _get_image_at_index(self, idx: int) -> Image.Image:
        path = self._get_path_at_index(idx)
        return Image.open(path).convert("RGB")


class CIFAR10WithNoise(NoiseTrackingMixin, datasets.CIFAR10):
    """CIFAR-10 dataset with label/augmentation noise tracking."""

    dataset_name = "cifar10"
    num_classes = 10

    def __init__(self, root: str, train: bool = True, transform=None, target_transform=None,
                 download: bool = False, noise_ratio: float = 0.0, seed: int = 42,
                 apply_noise: bool = True):
        super().__init__(root=root, train=train, transform=transform, target_transform=target_transform, download=download)
        self._init_noise_buffers(len(self.targets))
        if train and apply_noise and noise_ratio > 0.0:
            self.apply_label_noise(noise_ratio=noise_ratio, num_classes=self.num_classes, seed=seed)

    def _get_target_at_index(self, idx: int) -> int:
        return int(self.targets[idx])

    def _set_target_at_index(self, idx: int, new_target: int):
        self.targets[idx] = int(new_target)

    def _get_path_at_index(self, idx: int) -> str:
        # CIFAR-10 does not expose real file paths; emit an informative placeholder
        split = "train" if self.train else "test"
        return f"{self.dataset_name}_{split}_{idx}"

    def __getitem__(self, index):
        """
        Override to ensure PIL creates a fresh RGB image per sample.
        Helps avoid rare Pillow decoder issues seen under DataLoader workers.
        """
        img_array, target = self.data[index], self.targets[index]
        img = Image.fromarray(img_array, mode="RGB").copy()

        if self.transform is not None:
            try:
                img = self.transform(img)
            except SystemError as exc:
                raise SystemError(f"PIL transform pipeline failed for CIFAR10 index {index}") from exc

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def _get_image_at_index(self, idx: int) -> Image.Image:
        img_array = self.data[idx]
        return Image.fromarray(img_array, mode="RGB").copy()


class CIFAR100WithNoise(CIFAR10WithNoise, datasets.CIFAR100):
    """CIFAR-100 dataset with label/augmentation noise tracking."""

    dataset_name = "cifar100"
    num_classes = 100

    def __init__(self, root: str, train: bool = True, transform=None, target_transform=None,
                 download: bool = False, noise_ratio: float = 0.0, seed: int = 42,
                 apply_noise: bool = True):
        datasets.CIFAR100.__init__(self, root=root, train=train, transform=transform,
                                   target_transform=target_transform, download=download)
        self._init_noise_buffers(len(self.targets))
        if train and apply_noise and noise_ratio > 0.0:
            self.apply_label_noise(noise_ratio=noise_ratio, num_classes=self.num_classes, seed=seed)


def build_cifar_transforms(
    img_size: int = 224,
    randaugment_n: int = 0,
    randaugment_m: int = 9,
    noise_mode: str = "mislabel",
    noise_ratio: float = 0.0,
    use_trivial_augment: bool = False,
):
    randaugment_n = max(0, int(randaugment_n))
    randaugment_m = max(0, int(randaugment_m))
    noise_mode = (noise_mode or "mislabel").lower()
    noise_ratio = max(0.0, float(noise_ratio))

    trivial_applied = False
    train_aug = [
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
    ]
    if use_trivial_augment:
        if randaugment_n > 0:
            print("[Info] use_trivial_augment enabled; ignoring RandAugment parameters.")
        augment_cls = getattr(transforms, "TrivialAugmentWide", None)
        if augment_cls is not None:
            train_aug.append(augment_cls())
            trivial_applied = True
        else:
            print("[Warn] torchvision.transforms.TrivialAugmentWide unavailable; falling back to RandAugment.")

    if not trivial_applied and randaugment_n > 0:
        try:
            train_aug.append(transforms.RandAugment(num_ops=randaugment_n, magnitude=randaugment_m))
        except AttributeError:
            print("[Warn] torchvision.transforms.RandAugment unavailable; proceeding without RandAugment.")

    train_aug.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    if noise_mode == "aug_noise" and noise_ratio > 0.0:
        corruption_ops = transforms.RandomApply([
            transforms.ColorJitter(brightness=0.4 * noise_ratio, contrast=0.4 * noise_ratio,
                                   saturation=0.4 * noise_ratio, hue=0.1 * noise_ratio),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5 + noise_ratio)),
            transforms.RandomAdjustSharpness(sharpness_factor=max(0.1, 1.0 - noise_ratio), p=1.0),
        ], p=min(1.0, noise_ratio))
        train_aug.insert(-2, corruption_ops)
    train_tf = transforms.Compose(train_aug)

    eval_tf = transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class ImageNetValWithTxt(Dataset):
    """
    Validation dataset when val/ contains flat JPEG files and labels are given by a txt mapping.
    Two supported formats:
      (A) "filename wnid" per line  (space separated)
      (B) Official ordering file: only wnid per line; we sort files by name and align.

    To map wnid -> class index, we reuse the class_to_idx from the train ImageFolder.
    """
    def __init__(self, val_dir: str, labels_txt: str, class_to_idx: Dict[str, int], transform=None):
        self.val_dir = val_dir
        self.transform = transform

        # collect all image files
        files = [f for f in os.listdir(val_dir) if f.lower().endswith((".jpeg", ".jpg", ".png"))]
        files.sort()
        self.files = files

        # parse txt
        wnids_by_file = {}
        lines = []
        with open(labels_txt, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                lines.append(line)

        # Detect format
        has_filename = any(" " in ln for ln in lines)
        if has_filename:
            # "filename wnid"
            for ln in lines:
                fname, wnid = ln.split()
                wnids_by_file[fname] = wnid
            self.targets = [class_to_idx[wnids_by_file[f]] for f in self.files]
        else:
            # Only wnid per line, must align with sorted file list
            if len(lines) != len(self.files):
                raise ValueError(
                    f"Label lines ({len(lines)}) != #files ({len(self.files)}). "
                    "If you are using official ground truth list, make sure your val files match ImageNet naming.")
            wnids = lines
            self.targets = [class_to_idx[wnid] for wnid in wnids]

        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from PIL import Image
        path = os.path.join(self.val_dir, self.files[idx])
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = self.targets[idx]
        return img, target

    def _get_path_at_index(self, idx: int) -> str:
        return os.path.join(self.val_dir, self.files[idx])

    def load_raw_image(self, idx: int) -> Image.Image:
        path = self._get_path_at_index(idx)
        return Image.open(path).convert("RGB")

    def get_label(self, idx: int) -> int:
        return int(self.targets[idx])


def build_imagenet_transforms(
    resize: int = 256,
    crop: int = 224,
    randaugment_n: int = 0,
    randaugment_m: int = 9,
    noise_mode: str = "mislabel",
    noise_ratio: float = 0.0,
):
    randaugment_n = max(0, int(randaugment_n))
    randaugment_m = max(0, int(randaugment_m))
    noise_mode = (noise_mode or "mislabel").lower()
    noise_ratio = max(0.0, float(noise_ratio))

    train_ops = [
        transforms.RandomResizedCrop(crop),
        transforms.RandomHorizontalFlip(),
    ]
    if randaugment_n > 0:
        try:
            train_ops.append(transforms.RandAugment(num_ops=randaugment_n, magnitude=randaugment_m))
        except AttributeError:
            print("[Warn] torchvision.transforms.RandAugment unavailable; proceeding without RandAugment.")

    train_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if noise_mode == "aug_noise" and noise_ratio > 0.0:
        corruption_ops = transforms.RandomApply([
            transforms.ColorJitter(brightness=0.2 + 0.5 * noise_ratio, contrast=0.2 + 0.5 * noise_ratio,
                                   saturation=0.2 + 0.5 * noise_ratio, hue=0.1 * noise_ratio),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 0.8 + noise_ratio)),
        ], p=min(1.0, 0.5 + noise_ratio / 2.0))
        train_ops.insert(-2, corruption_ops)
    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def get_data_loaders(
    data_root: Optional[str] = None,
    train_subdir: str = "train",
    val_subdir: str = "val",
    val_labels_txt: Optional[str] = None,
    batch_size: int = 256,
    num_workers: int = 8,
    noise_ratio: float = 0.0,
    seed: int = 42,
    num_classes: int = 1000,
    split_val_for_test: float = 0.0,
    root: Optional[str] = None,
    validation_split: float = 0.0,
    randaugment_n: int = 0,
    randaugment_m: int = 9,
    noise_mode: str = "mislabel",
    enforce_clean_val: bool = True,
    enforce_clean_test: bool = True,
    split_seed: int = 42,
    pin_memory: bool = True,
    persistent_workers: Optional[bool] = None,
    dataset_name: Optional[str] = None,
    use_trivial_augment: bool = False,
) -> LoaderBundle:
    """
    Returns:
      full_train_dataset, train_loader, val_loader, test_loader

    - If val_labels_txt is provided and val/ is flat files, uses ImageNetValWithTxt.
    - Otherwise, assumes val/ is already class-per-folder (ImageFolder).
    - If split_val_for_test > 0.0, split the official val set into (val, test).
      Otherwise, test_loader is returned as the same as val_loader.
    - Injects label noise into the TRAIN set only, with tracking.
    For CIFAR-10 compatibility, pass `root=...` and optionally `validation_split`.
    RandAugment is toggled via randaugment_n > 0.
    """

    noise_mode = (noise_mode or "mislabel").lower()
    enforce_clean_val = bool(enforce_clean_val)
    enforce_clean_test = bool(enforce_clean_test)
    split_seed = int(split_seed)
    effective_pin_memory = bool(pin_memory)
    if persistent_workers is None:
        effective_persistent_workers = num_workers > 0
    else:
        effective_persistent_workers = bool(persistent_workers) and num_workers > 0

    if root is not None:
        cifar_name = (dataset_name or "cifar10").lower()
        return _get_cifar_loaders(
            root=root,
            dataset_name=cifar_name,
            noise_mode=noise_mode,
            noise_ratio=noise_ratio,
            batch_size=batch_size,
            validation_split=validation_split,
            num_workers=num_workers,
            seed=seed,
            split_seed=split_seed,
            randaugment_n=randaugment_n,
            randaugment_m=randaugment_m,
            enforce_clean_val=enforce_clean_val,
            enforce_clean_test=enforce_clean_test,
            pin_memory=effective_pin_memory,
            persistent_workers=effective_persistent_workers,
            use_trivial_augment=use_trivial_augment,
        )

    if data_root is None:
        raise ValueError("data_root must be provided for ImageNet-style datasets")

    train_dir = os.path.join(data_root, train_subdir)
    val_dir = os.path.join(data_root, val_subdir)

    dataset_tag = (dataset_name or "imagenet").lower()

    train_tf, eval_tf = build_imagenet_transforms(
        randaugment_n=randaugment_n,
        randaugment_m=randaugment_m,
        noise_mode=noise_mode,
        noise_ratio=noise_ratio,
    )

    # Train dataset (class-per-folder)
    train_ds = ImageNetTrainDataset(train_dir, transform=train_tf)
    train_ds.train_transform = train_tf
    train_ds.eval_transform = eval_tf

    # Optional label-noise injection on train set
    if noise_mode == "mislabel" and noise_ratio > 0.0:
        train_ds.apply_label_noise(noise_ratio=noise_ratio, num_classes=num_classes, seed=seed)

    # Validation dataset
    if val_labels_txt is not None:
        # use flat val folder with labels mapping
        val_ds = ImageNetValWithTxt(val_dir, val_labels_txt, train_ds.class_to_idx, transform=eval_tf)
    else:
        # val is already class-per-folder
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)

    # Split val into (val, test) if requested
    n_val = len(val_ds)
    val_indices = list(range(n_val))
    test_indices = list(range(n_val))
    split_file_path = None

    if split_val_for_test and 0.0 < split_val_for_test < 1.0:
        split_path = _resolve_split_path(f"{dataset_tag}_valsplit", split_seed)
        split_file_path = str(split_path)
        if split_path.exists():
            with open(split_path, "r") as f:
                split_record = json.load(f)
            test_indices = split_record.get("test_indices", test_indices)
            val_indices = split_record.get("val_indices", val_indices)
        else:
            rng = random.Random(split_seed)
            perm = list(range(n_val))
            rng.shuffle(perm)
            n_test = int(round(split_val_for_test * n_val))
            n_test = max(1, min(n_val - 1, n_test))
            test_indices = perm[:n_test]
            val_indices = perm[n_test:]
            split_record = {
                "dataset": dataset_tag,
                "split_seed": split_seed,
                "version": 1,
                "val_count": len(val_indices),
                "test_count": len(test_indices),
                "val_fraction": float(split_val_for_test),
                "val_indices": val_indices,
                "test_indices": test_indices,
            }
            _atomic_json_dump(split_record, split_path)

    val_dataset = Subset(val_ds, val_indices) if val_indices else val_ds
    if enforce_clean_test:
        test_source = datasets.ImageFolder(val_dir, transform=eval_tf) if val_labels_txt is None else ImageNetValWithTxt(val_dir, val_labels_txt, train_ds.class_to_idx, transform=eval_tf)
        test_dataset = Subset(test_source, test_indices) if test_indices else test_source
    else:
        test_dataset = Subset(train_ds, test_indices) if test_indices else train_ds

    def _make_loader(dataset, shuffle):
        loader_kwargs = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=effective_pin_memory,
        )
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = effective_persistent_workers
        return DataLoader(dataset, **loader_kwargs)

    train_loader = _make_loader(train_ds, shuffle=True)
    val_loader = _make_loader(val_dataset, shuffle=False)
    test_loader = _make_loader(test_dataset, shuffle=False)

    metadata = {
        "dataset": dataset_tag,
        "split_seed": split_seed,
        "split_file": split_file_path,
        "noise_mode": noise_mode,
        "noise_ratio": float(noise_ratio),
        "enforce_clean_val": enforce_clean_val,
        "enforce_clean_test": enforce_clean_test,
        "split_val_for_test": float(split_val_for_test),
        "use_trivial_augment": bool(use_trivial_augment),
        "train_size": len(train_ds),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "pin_memory": effective_pin_memory,
        "persistent_workers": effective_persistent_workers,
    }

    train_ds.metadata = metadata
    return LoaderBundle(
        train_dataset=train_ds,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        metadata=metadata,
    )


def _get_cifar_loaders(
    root: str,
    dataset_name: str,
    noise_mode: str,
    noise_ratio: float,
    batch_size: int,
    validation_split: float,
    num_workers: int,
    seed: int,
    split_seed: int,
    randaugment_n: int,
    randaugment_m: int,
    enforce_clean_val: bool,
    enforce_clean_test: bool,
    pin_memory: bool,
    persistent_workers: Optional[bool],
    use_trivial_augment: bool,
) -> LoaderBundle:
    dataset_name = dataset_name.lower()
    if dataset_name not in {"cifar10", "cifar100"}:
        raise ValueError(f"Unsupported CIFAR dataset: {dataset_name}")

    dataset_cls = CIFAR10WithNoise if dataset_name == "cifar10" else CIFAR100WithNoise
    num_classes = dataset_cls.num_classes

    train_tf, eval_tf = build_cifar_transforms(
        randaugment_n=randaugment_n,
        randaugment_m=randaugment_m,
        noise_mode=noise_mode,
        noise_ratio=noise_ratio,
        use_trivial_augment=use_trivial_augment,
    )

    train_full = dataset_cls(
        root=root,
        train=True,
        download=True,
        transform=train_tf,
        noise_ratio=0.0,
        seed=seed,
        apply_noise=False,
    )
    clean_reference = dataset_cls(
        root=root,
        train=True,
        download=True,
        transform=eval_tf,
        noise_ratio=0.0,
        seed=seed,
        apply_noise=False,
    )
    train_full.train_transform = train_tf
    train_full.eval_transform = eval_tf
    train_full.eval_dataset = clean_reference
    test_data = dataset_cls(
        root=root,
        train=False,
        download=True,
        transform=eval_tf,
        noise_ratio=0.0,
        seed=seed,
        apply_noise=False,
    )

    val_fraction = max(0.0, min(1.0, validation_split))
    split_payload = _load_or_create_cifar_split(
        dataset_name=dataset_name,
        split_seed=split_seed,
        labels=list(clean_reference.targets),
        num_classes=num_classes,
        val_fraction=val_fraction,
        test_size=len(test_data),
    )

    record = split_payload["record"]
    train_indices = record.get("train_indices", [])
    val_indices = record.get("val_indices", [])
    test_indices = record.get("test_indices", list(range(len(test_data))))

    if noise_mode == "mislabel" and noise_ratio > 0.0:
        train_full.apply_label_noise(
            noise_ratio=noise_ratio,
            num_classes=num_classes,
            seed=seed,
            indices=train_indices,
        )

    train_full.active_train_indices = list(train_indices)
    train_full.active_val_indices = list(val_indices)
    train_full.split_file = split_payload["path"]
    train_full.noise_mode = noise_mode

    train_subset = Subset(train_full, train_indices) if train_indices else train_full
    if val_indices:
        if enforce_clean_val:
            val_dataset = Subset(clean_reference, val_indices)
        else:
            val_dataset = Subset(train_full, val_indices)
    else:
        if enforce_clean_val:
            val_dataset = dataset_cls(
                root=root,
                train=False,
                download=True,
                transform=eval_tf,
                noise_ratio=0.0,
                seed=seed,
                apply_noise=False,
            )
        else:
            val_dataset = train_full

    if enforce_clean_test:
        test_dataset = Subset(test_data, test_indices) if test_indices else test_data
    else:
        # Allow evaluation on the (potentially) noisy training copy if explicitly requested.
        test_dataset = Subset(train_full, test_indices) if test_indices else train_full

    effective_pin_memory = bool(pin_memory)
    if persistent_workers is None:
        effective_persistent_workers = num_workers > 0
    else:
        effective_persistent_workers = bool(persistent_workers) and num_workers > 0

    def _make_loader(dataset, shuffle):
        loader_kwargs = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=effective_pin_memory,
        )
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = effective_persistent_workers
        return DataLoader(dataset, **loader_kwargs)

    train_loader = _make_loader(train_subset, shuffle=True)
    val_loader = _make_loader(val_dataset, shuffle=False)
    test_loader = _make_loader(test_dataset, shuffle=False)

    metadata = {
        "dataset": dataset_name,
        "split_seed": split_seed,
        "split_file": split_payload["path"],
        "noise_mode": noise_mode,
        "noise_ratio": float(noise_ratio),
        "validation_fraction": val_fraction,
        "use_trivial_augment": bool(use_trivial_augment),
        "enforce_clean_val": bool(enforce_clean_val),
        "enforce_clean_test": bool(enforce_clean_test),
        "train_size": len(train_subset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "pin_memory": effective_pin_memory,
        "persistent_workers": effective_persistent_workers,
    }

    train_full.metadata = metadata
    return LoaderBundle(
        train_dataset=train_full,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        metadata=metadata,
    )
