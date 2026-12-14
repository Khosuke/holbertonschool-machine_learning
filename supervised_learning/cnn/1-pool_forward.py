#!/usr/bin/env python3
"""
Module that performs forward propagation over a pooling layer
of a neural network.
"""
import numpy as np


def pool_forward(A_prev, kernel_shape, stride=(1, 1), mode='max'):
    """
    Performs forward propagation over a pooling layer of a neural network

    Args:
        A_prev (numpy.ndarray): array of shape (m, h_prev, w_prev, c_prev)
            containing the output of the previous layer
            - m is the number of examples
            - h_prev is the height of the previous layer
            - w_prev is the width of the previous layer
            - c_prev is the number of channels in the previous layer
        kernel_shape (tuple): (kh, kw) containing the size of the kernel
            for the pooling
            - kh is the kernel height
            - kw is the kernel width
        stride (tuple): (sh, sw) containing the strides for the pooling
            - sh is the stride for the height
            - sw is the stride for the width
        mode (str): either 'max' or 'avg', indicating whether to perform
            maximum or average pooling, respectively

    Returns:
        numpy.ndarray: the output of the pooling layer
    """
    m, h, w, c = A_prev.shape
    kh, kw = kernel_shape
    sh, sw = stride
    out_h = (h - kh) // sh + 1
    out_w = (w - kw) // sw + 1
    output = np.zeros((m, out_h, out_w, c))
    for i in range(out_h):
        top = i * sh
        for j in range(out_w):
            left = j * sw
            window = A_prev[:, top:top + kh, left:left + kw]
            if mode == 'max':
                output[:, i, j] = np.max(window, axis=(1, 2))
            else:
                output[:, i, j] = np.mean(window, axis=(1, 2))
    return output
