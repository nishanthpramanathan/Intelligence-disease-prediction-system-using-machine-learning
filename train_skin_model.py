import os
import json
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# Dataset path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR, "data", "skin_dataset"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "skin_model.keras")

# Create models folder
os.makedirs(MODEL_DIR, exist_ok=True)

# Check dataset
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "Skin dataset folder not found!"
    )

# Image preprocessing
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

# Training data
train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(180, 180),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

# Validation data
val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(180, 180),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# Check classes
if train_data.num_classes < 2:
    raise ValueError(
        "Dataset must contain at least 2 disease classes."
    )

# CNN model
model = models.Sequential([
    layers.Input(shape=(180, 180, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(
        train_data.num_classes,
        activation="softmax"
    )
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train model
print("Starting Skin Disease Model Training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[early_stop]
)

# Save model
model.save(MODEL_PATH)

# Save class names
class_names = {
    str(value): key
    for key, value in train_data.class_indices.items()
}

with open(
    os.path.join(MODEL_DIR, "skin_classes.json"),
    "w"
) as file:
    json.dump(class_names, file)

print("Model training completed!")
print("Model saved at:", MODEL_PATH)
print("Classes saved successfully!")