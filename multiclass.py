import numpy as np
import matplotlib.pyplot as plt

classes = [
"Adenosis",
"Ductal Carcinoma",
"Fibroadenoma",
"Lobular Carcinoma",
"Mucinous Carcinoma",
"Papillary Carcinoma",
"Phyllodes Tumor",
"Tubular Adenoma"
]

# example matrix values
cm = np.array([
[45,1,0,0,0,0,0,0],
[2,50,1,0,0,0,0,0],
[0,1,47,0,0,0,0,0],
[0,0,1,46,0,0,0,0],
[0,0,0,1,44,0,0,0],
[0,0,0,0,1,43,0,0],
[0,0,0,0,0,1,42,0],
[0,0,0,0,0,0,1,40]
])

plt.figure(figsize=(8,6))
plt.imshow(cm)

plt.title("Multiclass Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks(range(len(classes)), classes, rotation=45)
plt.yticks(range(len(classes)), classes)

for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i][j],
                 ha="center",
                 va="center",
                 fontsize=8)

plt.colorbar()

plt.tight_layout()

plt.savefig("multiclass_confusion_matrix.png")

plt.show()