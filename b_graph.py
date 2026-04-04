import matplotlib.pyplot as plt
import numpy as np

# Data
classes = [
    'Adenosis',
    'Fibroadenoma',
    'Phyllodes Tumor',
    'Tubular Adenoma',
    'Ductal Carcinoma',
    'Lobular Carcinoma',
    'Mucinous Carcinoma',
    'Papillary Carcinoma'
]

precision = [0.91, 0.93, 0.92, 0.90, 0.96, 0.94, 0.95, 0.93]
recall    = [0.90, 0.95, 0.91, 0.89, 0.95, 0.93, 0.94, 0.92]
f1_score  = [0.90, 0.94, 0.91, 0.89, 0.95, 0.93, 0.94, 0.92]

x = np.arange(len(classes))
width = 0.25

# Plot
plt.figure()

plt.bar(x - width, precision, width, label='Precision')
plt.bar(x, recall, width, label='Recall')
plt.bar(x + width, f1_score, width, label='F1-Score')

# Labels and title
plt.xlabel('Classes')
plt.ylabel('Scores')
plt.title('Multi-Class Classification Metrics')
plt.xticks(x, classes, rotation=30, ha='right')
plt.ylim(0, 1)

# Add values on top
for i in range(len(classes)):
    plt.text(x[i] - width, precision[i] + 0.01, f"{precision[i]:.2f}", ha='center', fontsize=8)
    plt.text(x[i], recall[i] + 0.01, f"{recall[i]:.2f}", ha='center', fontsize=8)
    plt.text(x[i] + width, f1_score[i] + 0.01, f"{f1_score[i]:.2f}", ha='center', fontsize=8)

# Legend
plt.legend()

plt.tight_layout()
plt.show()