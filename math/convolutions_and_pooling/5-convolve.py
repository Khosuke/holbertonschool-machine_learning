#!/usr/bin/env python3
"""
This module implements one function
def convolve(images, kernels, padding='same', stride=(1, 1)):
"""
import numpy as np


def convolve(images, kernels, padding='same', stride=(1, 1)):
    """
    Performs a convolution on images using multiple kernels.

    Args:
        images: numpy.ndarray with shape (m, h, w, c) containing multiple
            images.
            m is the number of images.
            h is the height in pixels of the images.
            w is the width in pixels of the images.
            c is the number of channels in the images.
        kernels: numpy.ndarray with shape (kh, kw, c, nc) containing the
            kernels for the convolution.
            kh is the height of a kernel.
            kw is the width of a kernel.
            c is the number of channels in the images.
            nc is the number of kernels.
        padding: tuple of (ph, pw), 'same' or 'valid'.
            if 'same', performs a same convolution.
            if 'valid', performs a valid convolution.
            if a tuple, the images are padded with 0's:
                ph is the padding for the height of the images.
                pw is the padding for the width of the images.
        stride: tuple of (sh, sw).
            sh is the stride for the height of the images.
            sw is the stride for the width of the images.
    Returns:
        numpy.ndarray containing the convolved images.
    """
    m, h, w, c = images.shape
    kh, kw, _, nc = kernels.shape
    sh, sw = stride
    if padding == "same":
        total_h = (h - 1) * sh + kh - h
        total_w = (w - 1) * sw + kw - w
        ph = int(np.ceil(total_h / 2))
        pw = int(np.ceil(total_w / 2))
    elif padding == "valid":
        ph, pw = 0, 0
    else:
        ph, pw = padding
    padded = np.pad(images, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    out_h = (h + 2 * ph - kh) // sh + 1
    out_w = (w + 2 * pw - kw) // sw + 1
    output = np.zeros((m, out_h, out_w, nc))
    for i in range(out_h):
        top = i * sh
        for j in range(out_w):
            left = j * sw
            window = padded[:, top:top + kh, left:left + kw]
            for k in range(nc):
                kernel = kernels[:, :, :, k]
                output[:, i, j, k] = np.sum(window * kernel, axis=(1, 2, 3))
    return output
