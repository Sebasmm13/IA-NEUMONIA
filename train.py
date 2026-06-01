import os
import random
import numpy as np

# Parche para compatibilidad entre tensorflowjs y versiones nuevas de numpy
np.object = object
np.bool = bool
np.complex = complex

import tensorflow as tf
import tensorflowjs as tfjs

# Configuracion
IMAGE_SIZE = 128
MAX_IMAGES = 300 # Limitado para que entrene rápido aquí en el servidor

base_dir = os.path.join('..', 'chest_xray', 'train')
normal_dir = os.path.join(base_dir, 'NORMAL')
pneumonia_dir = os.path.join(base_dir, 'PNEUMONIA')

def load_images(dir_path, label):
    files = [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(files)
    files = files[:MAX_IMAGES]
    images = []
    labels = []
    for f in files:
        try:
            img = tf.keras.utils.load_img(f, color_mode="grayscale", target_size=(IMAGE_SIZE, IMAGE_SIZE))
            img_array = tf.keras.utils.img_to_array(img) / 255.0
            images.append(img_array)
            labels.append(label)
        except Exception as e:
            pass
    return images, labels

print("Cargando imágenes NORMAL...")
normal_images, normal_labels = load_images(normal_dir, 0)
print("Cargando imágenes PNEUMONIA...")
pneumonia_images, pneumonia_labels = load_images(pneumonia_dir, 1)

X = np.array(normal_images + pneumonia_images)
y = np.array(normal_labels + pneumonia_labels)

# Mezclar los datos
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
y = y[indices]

print(f"Total imágenes cargadas: {X.shape[0]}. Construyendo arquitectura...")

# Construir el modelo
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Iniciando entrenamiento...")
model.fit(X, y, epochs=5, batch_size=32, validation_split=0.2)

print("Entrenamiento completado. Exportando modelo a TensorFlow.js...")
tfjs.converters.save_keras_model(model, 'model')
print("Modelo guardado correctamente en la carpeta /model")
