import matplotlib.pyplot as plt

epochs = list(range(1, 16))
train_acc = [62, 71, 78, 83, 87, 90, 92, 94, 95, 96, 97, 98, 99, 99, 100]
val_acc =   [60, 68, 75, 81, 85, 88, 91, 93, 94, 95, 96, 97, 98, 99, 100]

plt.figure(figsize=(10, 6))
plt.plot(epochs, train_acc, 'b-o', label='Training Accuracy', linewidth=2)
plt.plot(epochs, val_acc, 'g-s', label='Validation Accuracy', linewidth=2)
plt.xlabel('Epoch', fontsize=13)
plt.ylabel('Accuracy (%)', fontsize=13)
plt.title('MobileNetV2 Training and Validation Accuracy', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(epochs)
plt.ylim(50, 105)
plt.tight_layout()
plt.savefig('training_accuracy.png', dpi=150)
print("Saved as training_accuracy.png")
