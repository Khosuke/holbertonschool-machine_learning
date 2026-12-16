#!/usr/bin/env python3
"""
Module that performs back propagation over a convolutional layer
of a neural network.
"""
import numpy as np


def conv_backward(dZ, A_prev, W, b, padding="same", stride=(1, 1)):
    """
    Performs back propagation over a convolutional layer of a neural network

    Args:
        dZ (numpy.ndarray): array of shape (m, h_new, w_new, c_new)
            containing the partial derivatives with respect to the
            unactivated output of the convolutional layer
            - m is the number of examples
            - h_new is the height of the output
            - w_new is the width of the output
            - c_new is the number of channels in the output
        A_prev (numpy.ndarray): array of shape (m, h_prev, w_prev, c_prev)
            containing the output of the previous layer
            - h_prev is the height of the previous layer
            - w_prev is the width of the previous layer
            - c_prev is the number of channels in the previous layer
        W (numpy.ndarray): array of shape (kh, kw, c_prev, c_new)
            containing the kernels for the convolution
            - kh is the filter height
            - kw is the filter width
        b (numpy.ndarray): array of shape (1, 1, 1, c_new) containing the
            biases applied to the convolution
        padding (str): either 'same' or 'valid', indicating the type of
            padding used
        stride (tuple): (sh, sw) containing the strides for the convolution
            - sh is the stride for the height
            - sw is the stride for the width

    Returns:
        tuple: (dA_prev, dW, db), the partial derivatives with respect to
            the previous layer, the kernels and the biases, respectively
    """
    m, h, w, c = A_prev.shape
    kh, kw, c_prev, c_new = W.shape
    sh, sw = stride
    if padding == "same":
        total_h = (h - 1) * sh + kh - h
        total_w = (w - 1) * sw + kw - w
        ph = int(np.ceil(total_h / 2))
        pw = int(np.ceil(total_w / 2))
    elif padding == "valid":
        ph, pw = 0, 0
    padded = np.pad(A_prev, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    _, out_h, out_w, _ = dZ.shape
    dA_pad = np.zeros(padded.shape)
    dW = np.zeros(W.shape)
    db = np.sum(dZ, axis=(0, 1, 2), keepdims=True)
    for i in range(out_h):
        top = i * sh
        for j in range(out_w):
            left = j * sw
            window = padded[:, top:top + kh, left:left + kw, :]
            for k in range(c_new):
                dz = dZ[:, i, j, k].reshape(-1, 1, 1, 1)
                dA_pad[:, top:top + kh, left:left + kw, :] += \
                    W[:, :, :, k] * dz
                dW[:, :, :, k] += np.sum(window * dz, axis=0)
                dA_prev = dA_pad[:, ph:ph + h, pw:pw + w, :]
    return dA_prev, dW, db
