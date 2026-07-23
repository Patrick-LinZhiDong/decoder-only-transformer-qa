# plot_evaluation_comparison.py

import matplotlib.pyplot as plt
import numpy as np

versions = ["Baseline", "Dropout", "Answer-only"]

test_loss = [5.4654, 4.1407, 5.0877]
perplexity = [236.3732, 62.8464, 162.0166]

x = np.arange(len(versions))

plt.figure(figsize=(8, 5))
plt.bar(x, test_loss)
plt.xticks(x, versions)
plt.ylabel("Test Loss")
plt.title("Test Loss Comparison Across Model Variants")
plt.tight_layout()
plt.savefig("test_loss_comparison_3_versions.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
plt.bar(x, perplexity)
plt.xticks(x, versions)
plt.ylabel("Perplexity")
plt.title("Perplexity Comparison Across Model Variants")
plt.tight_layout()
plt.savefig("perplexity_comparison_3_versions.png", dpi=300)
plt.show()

print("Saved test_loss_comparison_3_versions.png")
print("Saved perplexity_comparison_3_versions.png")