import matplotlib.pyplot as plt

# 1) 너가 eval_checkpoint.py로 측정한 baseline test accuracy
#    (ViT, from scratch, no filtering, just trained on noisy labels)
noise_levels = [0.0, 0.1, 0.2, 0.3]
baseline_test_acc = [
    0.9159,  # noise 0.0
    0.8537,  # noise 0.1
    0.7840,  # noise 0.2
    0.7097,  # noise 0.3
]

# 2) filtering + retrain 결과에서 뽑은 "best" test accuracy (보수적으로 conf=0.6 근처)
#    이 값들은 네가 정리한 retrain summary에서 가져온 값들
filtered_test_acc = [
    0.9781,  # noise 0.0 -> test_acc ~97.8%
    0.9707,  # noise 0.1 -> test_acc ~97.1%
    0.9579,  # noise 0.2 -> test_acc ~95.8%
    0.9352,  # noise 0.3 -> test_acc ~93.5%
]

plt.figure(figsize=(6,4), dpi=150)

plt.plot(noise_levels, baseline_test_acc,
         marker='o', linewidth=2, label='Baseline (no filtering)')
plt.plot(noise_levels, filtered_test_acc,
         marker='o', linewidth=2, label='After Filtering + Retrain')

plt.xlabel("Label Noise Ratio", fontsize=11)
plt.ylabel("Test Accuracy", fontsize=11)
plt.title("ViT Noise Robustness (CIFAR-10)", fontsize=12)
plt.ylim(0.65, 1.00)
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig("noise_vs_testacc.png")
print("Saved figure to noise_vs_testacc.png")