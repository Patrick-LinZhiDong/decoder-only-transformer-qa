# plot_training_loss.py

import matplotlib.pyplot as plt

steps = [
    0, 50, 100, 150, 200, 250, 300, 350, 400, 450,
    500, 550, 600, 650, 700, 750, 800, 850, 900, 950
]

losses = [
    7.8254, 5.5808, 5.0460, 4.7547, 4.1610,
    4.4782, 4.1887, 4.0347, 3.6481, 3.5781,
    3.5696, 3.1752, 3.3317, 2.9744, 2.7245,
    2.7943, 2.5259, 2.7553, 2.4826, 2.7061
]

plt.figure(figsize=(8, 5))
plt.plot(steps, losses, marker="o")
plt.xlabel("Training Step")
plt.ylabel("Training Loss")
plt.title("Training Loss Curve for Dropout-Enhanced Transformer")
plt.grid(True)
plt.tight_layout()
plt.savefig("training_loss_curve.png", dpi=300)
plt.show()

print("Saved figure to training_loss_curve.png")