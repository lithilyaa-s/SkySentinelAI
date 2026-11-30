import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
from pathlib import Path

# ==========================================================
# Configuration
# ==========================================================

DATASET_PATH = Path("data/classification_dataset")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# ==========================================================
# Load Test Dataset
# ==========================================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_ds.class_names

# ==========================================================
# Load Model
# ==========================================================

model = tf.keras.models.load_model("models/efficientnet.keras")

# ==========================================================
# Predictions
# ==========================================================

y_true = np.concatenate([y for _, y in test_ds])

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)

# ==========================================================
# Classification Report
# ==========================================================

print("\nClassification Report\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names
))

# ==========================================================
# Confusion Matrix
# ==========================================================

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("reports/confusion_matrix.png", dpi=300, bbox_inches="tight")
print("Confusion matrix saved to reports/confusion_matrix.png")
plt.close()