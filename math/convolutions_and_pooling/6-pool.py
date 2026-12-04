#!/usr/bin/env python3
"""
This module implements one function
def pool(images, kernel_shape, stride, mode='max'):
"""
import numpy as np


def pool(images, kernel_shape, stride, mode='max'):
    """
    Performs pooling on images.

    Args:
        images: numpy.ndarray with shape (m, h, w, c) containing multiple
            images.
            m is the number of images.
            h is the height in pixels of the images.
            w is the width in pixels of the images.
            c is the number of channels in the images.
        kernel_shape: tuple of (kh, kw) containing the kernel shape for
            the pooling.
            kh is the height of the kernel.
            kw is the width of the kernel.
        stride: tuple of (sh, sw).
            sh is the stride for the height of the images.
            sw is the stride for the width of the images.
        mode: indicates the type of pooling.
            'max' indicates max pooling.
            'avg' indicates average pooling.
    Returns:
        numpy.ndarray containing the pooled images.
    """
    m, h, w, c = images.shape
    kh, kw = kernel_shape
    sh, sw = stride
    out_h = (h - kh) // sh + 1
    out_w = (w - kw) // sw + 1
    output = np.zeros((m, out_h, out_w, c))
    for i in range(out_h):
        top = i * sh
        for j in range(out_w):
            left = j * sw
            window = images[:, top:top + kh, left:left + kw]
            if mode == 'max':
                output[:, i, j] = np.max(window, axis=(1, 2))
            else:
                output[:, i, j] = np.mean(window, axis=(1, 2))
    return output
