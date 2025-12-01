# vit_pipeline_refactor/model.py

from typing import Optional

import torch
import torch.nn as nn

try:
    import timm  # type: ignore
except ImportError:
    timm = None

try:
    # torchvision >= 0.13
    from torchvision.models.vision_transformer import vit_b_16, ViT_B_16_Weights
except Exception:  # pragma: no cover - fallback import path (older torchvision)
    from torchvision.models import vit_b_16  # type: ignore
    ViT_B_16_Weights = None  # type: ignore


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(max(0.0, drop_prob))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        drop_prob = self.drop_prob
        if drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        output = x.div(keep_prob) * random_tensor
        return output


def _inject_drop_path_torchvision(model: nn.Module, drop_path_rate: float) -> nn.Module:
    """
    Wraps torchvision encoder block dropouts with DropPath layers when the constructor
    does not support drop_path_rate natively.
    """
    if drop_path_rate <= 0.0:
        return model

    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if not layers:
        print("[Warn] Unable to locate ViT encoder layers for drop-path injection.")
        return model

    num_layers = len(layers)
    if num_layers == 0:
        return model

    drop_rates = torch.linspace(0.0, drop_path_rate, steps=num_layers).tolist()
    for block, prob in zip(layers, drop_rates):
        if prob <= 0.0:
            continue
        if getattr(block, "_drop_path_wrapped", False):
            if hasattr(block, "drop_path1"):
                block.drop_path1.drop_prob = prob
            if hasattr(block, "drop_path2"):
                block.drop_path2.drop_prob = prob
            continue

        required_attrs = ("dropout", "dropout2")
        if not all(hasattr(block, attr) for attr in required_attrs):
            print("[Warn] Encoder block structure unexpected; skipping drop-path injection.")
            continue

        drop_path1 = DropPath(prob)
        drop_path2 = DropPath(prob)
        block.dropout = nn.Sequential(block.dropout, drop_path1)
        block.dropout2 = nn.Sequential(block.dropout2, drop_path2)
        block.drop_path1 = drop_path1
        block.drop_path2 = drop_path2
        block._drop_path_wrapped = True

    return model


def build_vit_model(num_labels: int = 10,
                    pretrained: bool = True,
                    drop_path_rate: float = 0.0,
                    pretrained_source: str = "auto",
                    model_name: str = "vit_base_patch16_224") -> nn.Module:
    """
    Build a ViT-B/16 model with optional stochastic depth support.

    Args:
        num_labels: number of output classes.
        pretrained: whether to load pretrained weights when available.
        drop_path_rate: stochastic depth drop-path rate.
        pretrained_source: 'auto', 'timm', or 'torchvision' backend preference.
        model_name: timm model identifier when using timm backend.
    """
    drop_path_rate = float(max(0.0, drop_path_rate or 0.0))
    backend_choice = (pretrained_source or "auto").lower()

    if backend_choice in ("auto", "timm") and timm is not None:
        try:
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_labels,
                drop_path_rate=drop_path_rate,
            )
            return model
        except Exception as exc:
            if backend_choice == "timm":
                raise
            print(f"[Warn] Failed to build ViT via timm ({exc}). Falling back to torchvision.")

    weights: Optional[ViT_B_16_Weights] = None
    if pretrained and ViT_B_16_Weights is not None:
        weights = ViT_B_16_Weights.IMAGENET1K_V1

    vit_kwargs = {}
    if drop_path_rate > 0.0:
        vit_kwargs["drop_path_rate"] = drop_path_rate

    try:
        model = vit_b_16(weights=weights if pretrained else None, **vit_kwargs)
    except TypeError:
        # Older torchvision versions without drop_path_rate support.
        vit_kwargs.pop("drop_path_rate", None)
        model = vit_b_16(weights=weights if pretrained else None, **vit_kwargs)
        model = _inject_drop_path_torchvision(model, drop_path_rate)
    except Exception as exc:
        if pretrained:
            print(f"[Warn] Pretrained torchvision ViT unavailable ({exc}). Falling back to random init.")
        model = vit_b_16(weights=None, **{k: v for k, v in vit_kwargs.items() if k != "drop_path_rate"})
        model = _inject_drop_path_torchvision(model, drop_path_rate)
    else:
        # Some torchvision builds ignore drop_path_rate; inject manually if needed.
        if drop_path_rate > 0.0 and not vit_kwargs:
            model = _inject_drop_path_torchvision(model, drop_path_rate)

    # Replace the classifier head with the desired output dimension.
    if hasattr(model, "heads") and hasattr(model.heads, "head"):
        in_features = model.heads.head.in_features
        model.heads = nn.Sequential(nn.Linear(in_features, num_labels))
    elif hasattr(model, "head") and isinstance(model.head, nn.Module):
        in_features = model.head.in_features  # type: ignore[attr-defined]
        model.head = nn.Linear(in_features, num_labels)
    else:
        raise AttributeError("Unexpected ViT model structure; cannot replace classification head.")

    return model
