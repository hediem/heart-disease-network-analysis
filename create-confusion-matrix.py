import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Confusion matrix data
confusion_matrix = np.array([[306, 105], [44, 428]])

# Labels for the axes
labels = ['Negative', 'Positive']

# Create the heatmap
plt.figure(figsize=(8, 6))
heatmap = sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels,
                      annot_kws={"size": 32})

# Set font sizes for color bar and other labels
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=18)
# cbar.set_label('Counts', fontsize=20)

# Add labels, title, and adjust font size
plt.xlabel('Predicted', fontsize=22)
plt.ylabel('Actual', fontsize=22)
plt.title('Confusion Matrix', fontsize=20)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.show()