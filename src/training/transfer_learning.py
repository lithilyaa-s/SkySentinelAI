import tensorflow as tf
from pathlib import Path

# =====================================================
# Configuration
# =====================================================

DATASET_PATH = Path("data/classification_dataset")

IMG_SIZE = (224,224)
BATCH_SIZE = 32
EPOCHS = 10

# =====================================================
# Dataset
# =====================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH/"train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH/"valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
valid_ds = valid_ds.prefetch(AUTOTUNE)

# =====================================================
# EfficientNetB0
# =====================================================

base_model = tf.keras.applications.EfficientNetB0(

    include_top=False,

    weights="imagenet",

    input_shape=(224,224,3)

)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224,224,3))

x = tf.keras.applications.efficientnet.preprocess_input(inputs)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(2,activation="softmax")(x)

model = tf.keras.Model(inputs,outputs)

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

history=model.fit(

    train_ds,

    validation_data=valid_ds,

    epochs=EPOCHS

)

model.save("models/efficientnet.keras")