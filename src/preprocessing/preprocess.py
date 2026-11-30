import tensorflow as tf
from pathlib import Path

# ==========================================================
# Dataset Configuration
# ==========================================================

DATASET_PATH = Path("data/classification_dataset")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# ==========================================================
# Load Datasets
# ==========================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ==========================================================
# Class Names
# ==========================================================

class_names = train_ds.class_names

print("\nClasses Found:")
print(class_names)

# ==========================================================
# Normalize Images
# ==========================================================

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
valid_ds = valid_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# ==========================================================
# Performance Optimization
# ==========================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(AUTOTUNE)
valid_ds = valid_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

print("\nDataset Loaded Successfully!")
print("Image Size :", IMG_SIZE)
print("Batch Size :", BATCH_SIZE)