import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

train_dir = r"C:\Users\14374\Desktop\CVI\Assignment2\Assignment2\Q1\train"
test_dir = r"C:\Users\14374\Desktop\CVI\Assignment2\Assignment2\Q1\test"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# ---------------------------
# DATA GENERATOR
# ---------------------------
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# ---------------------------
# MODEL 1: SIMPLE CNN
# ---------------------------
cnn_model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Conv2D(32, (3,3), activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation="relu"), layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

cnn_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history_cnn = cnn_model.fit(train_data, validation_data=val_data, epochs=5)

# ---------------------------
# MODEL 2: MobileNetV2
# ---------------------------
base_mnet = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_mnet.trainable = False

mobilenet_model = models.Sequential([
    base_mnet,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

mobilenet_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history_mnet = mobilenet_model.fit(train_data, validation_data=val_data, epochs=5)

# ---------------------------
# MODEL 3: ResNet50
# ---------------------------
base_res = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_res.trainable = False

resnet_model = models.Sequential([
    base_res,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

resnet_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history_res = resnet_model.fit(train_data, validation_data=val_data, epochs=5)


# ---------------------------
# SELECT BEST MODEL
# ---------------------------
acc_cnn = max(history_cnn.history["val_accuracy"])
acc_mnet = max(history_mnet.history["val_accuracy"])
acc_res = max(history_res.history["val_accuracy"])

print("\nValidation Accuracies:")
print("CNN:", acc_cnn)
print("MobileNetV2:", acc_mnet)
print("ResNet50:", acc_res)

best = None
best_name = ""

if acc_mnet >= acc_cnn and acc_mnet >= acc_res:
    best = mobilenet_model
    best_name = "mobilenet_best_model.h5"
elif acc_res >= acc_cnn and acc_res >= acc_mnet:
    best = resnet_model
    best_name = "resnet_best_model.h5"
else:
    best = cnn_model
    best_name = "cnn_best_model.h5"

best.save(best_name)
print("\nSaved BEST model as:", best_name)

import matplotlib.pyplot as plt

# Plot Training & Validation Accuracy


def plot_history(history, title):
    plt.figure(figsize=(7,5))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.show()

plot_history(history_cnn, "CNN Accuracy")
plot_history(history_mnet, "MobileNetV2 Accuracy")
plot_history(history_res, "ResNet50 Accuracy")


# Summary Bar Chart (Best Accuracies)
acc_values = [acc_cnn, acc_mnet, acc_res]
model_names = ["CNN", "MobileNetV2", "ResNet50"]

plt.figure(figsize=(7,5))
plt.bar(model_names, acc_values, color=["skyblue", "orange", "green"])
plt.title("Q1 – Best Validation Accuracy Comparison")
plt.ylabel("Validation Accuracy")
plt.ylim(0, 1)
plt.grid(axis="y")
plt.show()
