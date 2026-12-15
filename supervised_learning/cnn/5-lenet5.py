#!/usr/bin/env python3
"""
Module that builds a modified version of the LeNet-5 architecture
using keras.
"""
from tensorflow import keras as K


def lenet5(X):
    """
    Builds a modified version of the LeNet-5 architecture using keras

    The model consists of the following layers in order:
        - Convolutional layer with 6 kernels of shape 5x5, 'same' padding
        - Max pooling layer with 2x2 kernels and 2x2 strides
        - Convolutional layer with 16 kernels of shape 5x5, 'valid' padding
        - Max pooling layer with 2x2 kernels and 2x2 strides
        - Fully connected layer with 120 nodes
        - Fully connected layer with 84 nodes
        - Fully connected softmax output layer with 10 nodes
    All layers requiring initialization use the he_normal initializer
    (seed=0) and all hidden layers requiring activation use relu.

    Args:
        X (K.Input): input of shape (m, 28, 28, 1) containing the input
            images for the network
            - m is the number of images

    Returns:
        K.Model: the model compiled to use Adam optimization (with default
            hyperparameters) and accuracy metrics
    """
    x = K.layers.Conv2D(
        filters=6,
        kernel_size=(5, 5),
        padding='same',
        activation='relu',
        kernel_initializer=K.initializers.HeNormal(seed=0)
        )(X)
    x = K.layers.MaxPool2D(
        pool_size=(2, 2),
        strides=(2, 2)
        )(x)
    x = K.layers.Conv2D(
        filters=16,
        kernel_size=(5, 5),
        padding='valid',
        activation='relu',
        kernel_initializer=K.initializers.HeNormal(seed=0)
        )(x)
    x = K.layers.MaxPool2D(
        pool_size=(2, 2),
        strides=(2, 2)
        )(x)
    x = K.layers.Flatten()(x)
    x = K.layers.Dense(
            120,
            activation='relu',
            kernel_initializer=K.initializers.HeNormal(seed=0)
            )(x)
    x = K.layers.Dense(
            84,
            activation='relu',
            kernel_initializer=K.initializers.HeNormal(seed=0)
            )(x)
    x = K.layers.Dense(
            10,
            kernel_initializer=K.initializers.HeNormal(seed=0)
            )(x)
    x = K.layers.Softmax()(x)
    model = K.Model(inputs=X, outputs=x)
    optimizer = K.optimizers.Adam()
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model
