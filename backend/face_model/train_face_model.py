import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import json

# Paths
DATA_CSV = "fer2013.csv"  # Ensure this file exists in this directory
LABELS_JSON = "emotion_labels.json"
MODEL_OUT = "trained_model.h5"

# Load FER-2013 dataset
if not os.path.exists(DATA_CSV):
    raise FileNotFoundError(
        f"{DATA_CSV} not found. Download from Kaggle and place it next to this script."
    )

df = pd.read_csv(DATA_CSV)

emotion_map = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

# Save label map
with open(LABELS_JSON, "w") as f:
    json.dump(emotion_map, f)

# Preprocess data


def process_image(pixels: str) -> np.ndarray:
    img = np.array(pixels.split(), dtype="float32")
    img = img.reshape(48, 48, 1)
    img = img / 255.0
    return img


print("Processing images...")
df["pixels"] = df["pixels"].apply(process_image)
X = np.stack(df["pixels"].values)
y = to_categorical(df["emotion"], num_classes=7)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df["emotion"]
)

# Build CNN model
model = Sequential([
    Conv2D(64, (3, 3), activation="relu", input_shape=(48, 48, 1)),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),
    Flatten(),
    Dropout(0.5),
    Dense(256, activation="relu"),
    Dropout(0.3),
    Dense(7, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# Train
EPOCHS = int(os.getenv("EPOCHS", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 64))

print("Training model...")
history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
)

# Evaluate
print("Evaluating model...")
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc * 100:.2f}%")

# Save model
model.save(MODEL_OUT)
print(f"Model saved to {MODEL_OUT}")
print(f"Label map saved to {LABELS_JSON}")
