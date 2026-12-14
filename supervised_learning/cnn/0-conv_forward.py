#!/usr/bin/env python3
"""
Module that performs forward propagation over a convolutional layer
of a neural network.
"""
import numpy as np


def conv_forward(A_prev, W, b, activation, padding="same", stride=(1, 1)):
    """
    Performs forward propagation over a convolutional layer of a neural network

    Args:
        A_prev (numpy.ndarray): array of shape (m, h_prev, w_prev, c_prev)
            containing the output of the previous layer
            - m is the number of examples
            - h_prev is the height of the previous layer
            - w_prev is the width of the previous layer
            - c_prev is the number of channels in the previous layer
        W (numpy.ndarray): array of shape (kh, kw, c_prev, c_new)
            containing the kernels for the convolution
            - kh is the filter height
            - kw is the filter width
            - c_prev is the number of channels in the previous layer
            - c_new is the number of channels in the output
        b (numpy.ndarray): array of shape (1, 1, 1, c_new) containing the
            biases applied to the convolution
        activation (function): activation function applied to the
            convolution
        padding (str): either 'same' or 'valid', indicating the type of
            padding used
        stride (tuple): (sh, sw) containing the strides for the convolution
            - sh is the stride for the height
            - sw is the stride for the width

    Returns:
        numpy.ndarray: the output of the convolutional layer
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
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (w + 2 * pw - kw) // sw + 1
    output = np.zeros((m, out_h, out_w, c_new))
    for i in range(out_h):
        top = i * sh
        for j in range(out_w):
            left = j * sw
            for k in range(c_new):
                output[:, i, j, k] = np.sum(
                    padded[:, top:top + kh, left:left + kw, :] * W[:, :, :, k],
                    axis=(1, 2, 3))
    return activation(output + b)
