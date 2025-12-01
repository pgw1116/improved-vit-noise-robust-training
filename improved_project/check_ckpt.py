import torch
import argparse

def main(path):
    ckpt = torch.load(path, map_location="cpu")
    print(f"\n✅ Loaded checkpoint from: {path}")
    print(f"📦 Keys in checkpoint: {list(ckpt.keys())}")

    epoch = ckpt.get("epoch", "❌ Not found")
    val_acc = ckpt.get("best_val_acc", ckpt.get("val_acc", "❌ Not found"))
    train_loss = ckpt.get("train_loss", "❌ Not found")
    val_loss = ckpt.get("val_loss", "❌ Not found")

    print(f"🔢 Epoch: {epoch}")
    print(f"🎯 Validation Accuracy: {val_acc}")
    print(f"📉 Train Loss: {train_loss}")
    print(f"📉 Validation Loss: {val_loss}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to .pt checkpoint file")
    args = parser.parse_args()
    main(args.path)