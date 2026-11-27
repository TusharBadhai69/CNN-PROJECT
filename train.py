import tensorflow as tf
import tensorflow as tf

layers = tf.keras.layers
models = tf.keras.models
import json

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
DATA_DIR = "dataset"

# 1. Load & split dataset (80% training, 20% validation)
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
with open("classes.json", "w") as f:
    json.dump(class_names, f)

# 2. Build a beginner-friendly CNN
model = models.Sequential([
    layers.Rescaling(1.0 / 255, input_shape=(128, 128, 3)),
    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(len(class_names), activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 3. Train & save the model
model.fit(train_ds, validation_data=val_ds, epochs=10)
model.save("fruit_cnn_model.keras")
print("Model saved successfully!")