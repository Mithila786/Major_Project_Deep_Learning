import numpy as np
import matplotlib.pyplot as plt

# Example confusion matrix values
cm = np.array([
    [120, 10],
    [8, 150]
])

classes = ["Benign", "Malignant"]

plt.figure(figsize=(6,5))
plt.imshow(cm)

plt.title("Binary Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks([0,1], classes)
plt.yticks([0,1], classes)

# write numbers inside boxes
for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i][j],
                 ha="center",
                 va="center",
                 fontsize=14)

plt.colorbar()

plt.tight_layout()

plt.savefig("binary_confusion_matrix.png")

plt.show()