import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


MODEL_PATH = "mobilenet_best_model.h5"   # or resnet_best_model.h5, cnn_best_model.h5
model = tf.keras.models.load_model(MODEL_PATH)

print("Loaded model:", MODEL_PATH)

def predict_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        print(" Image not found:", image_path)
        return
    
    img_resized = cv2.resize(img, (224, 224))

    img_array = np.expand_dims(img_resized, axis=0)
    img_array = preprocess_input(img_array)

    pred = model.predict(img_array)[0][0]
    label = "Dog " if pred > 0.5 else "Cat "

    print(f"{image_path} → Prediction: {label}")


# -----------------------------------------------------
# TEST IMAGES
# -----------------------------------------------------

predict_image(r"C:\Users\14374\Desktop\CVI\testimages\cat1.jpeg")
predict_image(r"C:\Users\14374\Desktop\CVI\testimages\cat2.png")
predict_image(r"C:\Users\14374\Desktop\CVI\testimages\cat3.jpg")
predict_image(r"C:\Users\14374\Desktop\CVI\testimages\dog1.jpg")
predict_image(r"C:\Users\14374\Desktop\CVI\testimages\dog2.jpg")