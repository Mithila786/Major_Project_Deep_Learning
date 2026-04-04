import matplotlib.pyplot as plt
import numpy as np

# Data
classes = ['Benign', 'Malignant']
precision = [0.94, 0.96]
recall = [0.96, 0.94]
f1_score = [0.95, 0.95]

x = np.arange(len(classes))  # label locations
width = 0.25  # width of bars

# Create plot
plt.figure()

plt.bar(x - width, precision, width, label='Precision')
plt.bar(x, recall, width, label='Recall')
plt.bar(x + width, f1_score, width, label='F1-Score')

# Labels and title
plt.xlabel('Classes')
plt.ylabel('Scores')
plt.title('Classification Metrics Bar Graph')
plt.xticks(x, classes)
plt.ylim(0, 1)

# Add legend
plt.legend()

# Show values on top
for i in range(len(classes)):
    plt.text(x[i] - width, precision[i] + 0.01, f"{precision[i]:.2f}", ha='center')
    plt.text(x[i], recall[i] + 0.01, f"{recall[i]:.2f}", ha='center')
    plt.text(x[i] + width, f1_score[i] + 0.01, f"{f1_score[i]:.2f}", ha='center')

plt.tight_layout()
plt.show()