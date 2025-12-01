# vit_pipeline_refactor/visualize.py

import os
import matplotlib
# Use a non-interactive backend for headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
from torchvision import transforms
from tqdm import tqdm


def plot_confidence_distribution(model, dataloader, prefix, save_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    confidences = []
    predictions = []
    true_labels = []

    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Evaluating confidence dist"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            max_conf, preds = torch.max(probs, dim=1)

            confidences.extend(max_conf.cpu().numpy())
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(targets.numpy())

    plt.figure(figsize=(8, 6))
    plt.hist(confidences, bins=20, alpha=0.75, color='skyblue', edgecolor='gray')
    plt.title("Model Confidence Distribution")
    plt.xlabel("Confidence")
    plt.ylabel("Frequency")
    plt.grid(True)

    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{prefix}confidence_distribution.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved confidence distribution plot: {out_path}")
