import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(__file__).resolve().parent
paths = [
    "20251115_135744_cifar10_noise00_seed42.csv",
    "20251115_041313_cifar10_noise10_seed42.csv",
    "20251115_110257_cifar10_noise20_seed42.csv",
    "20251115_125621_cifar10_noise30_seed42.csv",
]

for p in paths:
    path = base_dir / p
    df = pd.read_csv(path)

    # 너무 넓으면 컬럼 수를 줄이고 싶으면 여기서 조정 (예: 앞 8개만)
    # df = df.iloc[:, :8]

    # 행/열 수에 따라 적당히 그림 크기 조정
    n_rows, n_cols = df.shape
    fig_width = max(6, n_cols * 1.2)
    fig_height = max(2, n_rows * 0.4)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)

    img_path = path.with_suffix(".png")
    plt.tight_layout()
    plt.savefig(img_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {img_path}")
