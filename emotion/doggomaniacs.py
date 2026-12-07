"""Architecture used by the supplied FER_Doggomaniacs weights-only model.

The upstream archive saves ``model.h5`` with ``save_weights`` semantics, so it
does not contain Keras model configuration.  This definition mirrors its
``classifierModel((48, 48, 1))`` notebook function exactly.
"""
from __future__ import annotations


def build_doggomaniacs_model():
    """Build the seven-class grayscale static-image FER architecture."""
    from tensorflow import keras
    from tensorflow.keras.layers import (Activation, BatchNormalization, Conv2D,
                                         Dense, Dropout, Flatten, Input, MaxPool2D)

    x_input = Input((48, 48, 1))
    x = Conv2D(64, (7, 7), strides=(2, 2), name="conv2")(x_input)
    x = Activation("relu")(x)
    x = MaxPool2D((3, 3), strides=(2, 2), name="max_pool2")(x)
    x = BatchNormalization()(x)
    x1 = Activation("relu")(Conv2D(96, (1, 1), name="conv4")(x))
    x2 = MaxPool2D((3, 3), strides=(1, 1), name="max_pool3")(x)
    x3 = Activation("relu")(Conv2D(208, (3, 3), name="conv5")(x1))
    x4 = Activation("relu")(Conv2D(64, (1, 1), name="conv6")(x2))
    chunk1 = keras.layers.concatenate([x3, x4], axis=3)
    x5 = Activation("relu")(Conv2D(96, (1, 1), name="conv7")(chunk1))
    x6 = MaxPool2D((3, 3), strides=(1, 1), name="max_pool4")(chunk1)
    x7 = Activation("relu")(Conv2D(208, (3, 3), name="conv8")(x5))
    x8 = Activation("relu")(Conv2D(64, (1, 1), name="conv9")(x6))
    chunk2 = keras.layers.concatenate([x7, x8], axis=3)
    out = Dense(7, activation="softmax", use_bias=True)(Dropout(0.5)(Flatten()(chunk2)))
    return keras.Model(inputs=x_input, outputs=out, name="Second")


def build_legacy_fer_cnn():
    """Build the compact 48x48 FER CNN used by the supplied ``model.h5``.

    Its HDF5 layer names and tensor shapes identify this common architecture:
    four valid 3x3 convolutions (32/64/128/128), three 2x2 pools, and a
    1024-unit dense classifier. It has the same seven-class ordering used by
    the Doggomaniacs real-time script.
    """
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
    return Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(48, 48, 1)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)), Dropout(0.25),
        Conv2D(128, (3, 3), activation="relu"), MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation="relu"), MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25), Flatten(), Dense(1024, activation="relu"), Dropout(0.5),
        Dense(7, activation="softmax"),
    ])
