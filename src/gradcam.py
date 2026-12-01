import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def generate_gradcam_overlay(keras_model, pil_image, alpha=0.4):
    """
    Generate a Grad-CAM heatmap overlay on a PIL RGB image using the MobileNetV2 Keras model.
    """
    img_resized = pil_image.convert("RGB").resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32)
    preprocessed = preprocess_input(np.expand_dims(img_array.copy(), axis=0))

    base_model = keras_model.get_layer("mobilenetv2_1.00_224")
    last_conv_layer = base_model.get_layer("Conv_1")

    conv_model = tf.keras.Model(base_model.inputs, last_conv_layer.output)

    # Build classifier head on top of Conv_1 output
    head_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
    x = head_input
    for layer in keras_model.layers[2:]:
        x = layer(x)
    head_model = tf.keras.Model(head_input, x)

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(preprocessed)
        tape.watch(conv_outputs)
        preds = head_model(conv_outputs)
        pneumonia_score = preds[:, 0]

    grads = tape.gradient(pneumonia_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap.numpy(), 0)
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    orig_uint8 = np.uint8(img_array)
    overlay = cv2.addWeighted(orig_uint8, 1 - alpha, heatmap_color, alpha, 0)
    return overlay