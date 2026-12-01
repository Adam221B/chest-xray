import os
import time
import psutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Configuration & Dataset Paths
DATA_DIR = "data/chest_xray"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-3

MODELS_DIR = "models"
KERAS_PATH = os.path.join(MODELS_DIR, "mobilenet_xray.keras")
TFLITE_PATH = os.path.join(MODELS_DIR, "model_quant.tflite")

os.makedirs(MODELS_DIR, exist_ok=True)

# 2. Load Train, Validation & Test Datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# Preprocess images for MobileNetV2
train_ds = train_ds.map(
    lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
    num_parallel_calls=tf.data.AUTOTUNE,
).prefetch(tf.data.AUTOTUNE)

val_ds = val_ds.map(
    lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
    num_parallel_calls=tf.data.AUTOTUNE,
).prefetch(tf.data.AUTOTUNE)

test_ds = test_ds.map(
    lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
    num_parallel_calls=tf.data.AUTOTUNE,
).prefetch(tf.data.AUTOTUNE)

# 3. Build Transfer Learning Model (MobileNetV2)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# 4. Train, Evaluate (Val & Test) & Save Keras Model
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

_, val_acc = model.evaluate(val_ds, verbose=0)
_, test_acc = model.evaluate(test_ds, verbose=0)

model.save(KERAS_PATH)
keras_size_mb = os.path.getsize(KERAS_PATH) / (1024 * 1024)

# 5. Convert & Quantize to TFLite (Dynamic Range Quantization)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

tflite_size_mb = os.path.getsize(TFLITE_PATH) / (1024 * 1024)

# 6. TFLite Inference Latency & RAM Check
interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

sample_batch, _ = next(iter(test_ds))
sample_img = sample_batch[0:1].numpy().astype(np.float32)

# Warm-up run
interpreter.set_tensor(input_details[0]["index"], sample_img)
interpreter.invoke()

process = psutil.Process(os.getpid())
ram_before_mb = process.memory_info().rss / (1024 * 1024)

t0 = time.perf_counter()
interpreter.set_tensor(input_details[0]["index"], sample_img)
interpreter.invoke()
_ = interpreter.get_tensor(output_details[0]["index"])
latency_ms = (time.perf_counter() - t0) * 1000

ram_after_mb = process.memory_info().rss / (1024 * 1024)
peak_ram_mb = max(ram_before_mb, ram_after_mb)

print("\n--- Summary Metrics ---")
print(f"Validation Accuracy : {val_acc * 100:.2f}%")
print(f"Test Accuracy       : {test_acc * 100:.2f}%")
print(f"Keras Model Size    : {keras_size_mb:.2f} MB")
print(f"TFLite Quant Size   : {tflite_size_mb:.2f} MB")
print(f"Sample Latency      : {latency_ms:.2f} ms")
print(f"Process RAM Usage   : {peak_ram_mb:.1f} MB")