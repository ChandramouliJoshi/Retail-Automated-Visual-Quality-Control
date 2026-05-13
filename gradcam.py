import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model

model = load_model("model/model.h5")
base_model = model.layers[0]

def preprocess(path):
    img = cv2.imread(path)
    orig = img.copy()
    img = cv2.resize(img,(224,224))/255.0
    return np.expand_dims(img,0), orig

def gradcam(img_array):
    last_conv = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer
            break

    conv_model = Model(base_model.input, last_conv.output)

    classifier_input = tf.keras.Input(shape=last_conv.output.shape[1:])
    x = classifier_input
    for layer in model.layers[1:]:
        x = layer(x)
    classifier_model = Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_out = conv_model(img_array)
        tape.watch(conv_out)
        preds = classifier_model(conv_out)
        loss = preds[:,0]

    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0,1,2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled[...,tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = np.maximum(heatmap,0)

    if np.max(heatmap)!=0:
        heatmap/=np.max(heatmap)

    return heatmap

img_array, orig = preprocess("data/test/defect/sample.jpg")

heatmap = gradcam(img_array)

heatmap = cv2.resize(heatmap,(orig.shape[1],orig.shape[0]))
heatmap = np.uint8(255*heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

output = heatmap*0.4 + orig

cv2.imshow("GradCAM", output.astype("uint8"))
cv2.imshow("Original", orig)
cv2.waitKey(0)
cv2.destroyAllWindows()