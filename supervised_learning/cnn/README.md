# Project CNN (Convolutional Neural Network)

## Task 0. Convolutional Forward Prop

Write a function `def conv_forward(A_prev, W, b, activation, padding="same", stride=(1, 1)):` that performs forward propagation over a convolutional layer of a neural network:

- `A_prev` is a `numpy.ndarray` of shape `(m, h_prev, w_prev, c_prev)` containing the output of the previous layer
    - `m` is the number of examples
    - `h_prev` is the height of the previous layer
    - `w_prev` is the width of the previous layer
    - `c_prev` is the number of channels in the previous layer
- `W` is a `numpy.ndarray` of shape `(kh, kw, c_prev, c_new)` containing the kernels for the convolution
    - `kh` is the filter height
    - `kw` is the filter width
    - `c_prev` is the number of channels in the previous layer
    - `c_new` is the number of channels in the output
- `b` is a `numpy.ndarray` of shape `(1, 1, 1, c_new)` containing the biases applied to the convolution
- `activation` is an activation function applied to the convolution
- `padding` is a string that is either `same` or `valid`, indicating the type of padding used
- `stride` is a tuple of `(sh, sw)` containing the strides for the convolution
    - `sh` is the stride for the height
    - `sw` is the stride for the width
- Returns: the output of the convolutional layer

File: [0-conv_forward.py](0-conv_forward.py)

## Task 1. Pooling Forward Prop

Write a function `def pool_forward(A_prev, kernel_shape, stride=(1, 1), mode='max'):` that performs forward propagation over a pooling layer of a neural network:

- `A_prev` is a `numpy.ndarray` of shape `(m, h_prev, w_prev, c_prev)` containing the output of the previous layer
    - `m` is the number of examples
    - `h_prev` is the height of the previous layer
    - `w_prev` is the width of the previous layer
    - `c_prev` is the number of channels in the previous layer
- `kernel_shape` is a tuple of `(kh, kw)` containing the size of the kernel for the pooling
    - `kh` is the kernel height
    - `kw` is the kernel width
- `stride` is a tuple of `(sh, sw)` containing the strides for the pooling
    - `sh` is the stride for the height
    - `sw` is the stride for the width
- `mode` is a string containing either `max` or `avg`, indicating whether to perform maximum or average pooling, respectively
- Returns: the output of the pooling layer

File: [1-pool_forward.py](1-pool_forward.py)


## Task 4. LeNet-5 (Keras)

Write a function `def lenet5(X):` that builds a modified version of the `LeNet-5` architecture using `keras`:

- `X` is a `K.Input` of shape `(m, 28, 28, 1)` containing the input images for the network
    - `m` is the number of images
- The model should consist of the following layers in order:
    - Convolutional layer with 6 kernels of shape 5x5 with `same` padding
    - Max pooling layer with kernels of shape 2x2 with 2x2 strides
    - Convolutional layer with 16 kernels of shape 5x5 with `valid` padding
    - Max pooling layer with kernels of shape 2x2 with 2x2 strides
    - Fully connected layer with 120 nodes
    - Fully connected layer with 84 nodes
    - Fully connected softmax output layer with 10 nodes
- All layers requiring initialization should initialize their kernels with the `he_normal` initialization method
- The `seed` for the `he_normal` initializer should be set to `zero` for each layer to ensure reproducibility.
- All hidden layers requiring activation should use the `relu` activation function
- you may from tensorflow import keras as K
- Returns: a `K.Model` compiled to use `Adam` optimization (with default hyperparameters) and `accuracy` metrics

File: [5-lenet5.py](5-lenet5.py)


# Advanced Tasks

## Task 2 2. Convolutional Back Prop

Write a function `def conv_backward(dZ, A_prev, W, b, padding="same", stride=(1, 1)):` that performs back propagation over a convolutional layer of a neural network:

- `dZ` is a numpy.ndarray of shape `(m, h_new, w_new, c_new)` containing the partial derivatives with respect to the unactivated output of the convolutional layer
    - `m` is the number of examples
    - `h_new` is the height of the output
    - `w_new` is the width of the output
    - `c_new` is the number of channels in the output
- `A_prev` is a `numpy.ndarray` of shape `(m, h_prev, w_prev, c_prev)` containing the output of the previous layer
    - `h_prev` is the height of the previous layer
    - `w_prev` is the width of the previous layer
    - `c_prev` is the number of channels in the previous layer
- `W` is a `numpy.ndarray` of shape `(kh, kw, c_prev, c_new)` containing the kernels for the convolution
    - `kh` is the filter height
    - `kw` is the filter width
- `b` is a numpy.ndarray of shape `(1, 1, 1, c_new)` containing the biases applied to the convolution
- `padding` is a string that is either `same` or `valid`, indicating the type of padding used
- `stride` is a tuple of `(sh, sw)` containing the strides for the convolution
    - `sh` is the stride for the height
    - `sw` is the stride for the width
- Returns: the partial derivatives with respect to the previous layer (dA_prev), the kernels (dW), and the biases (db), respectively

File: [2-conv_backward.py](2-conv_backward.py)


## 3. Pooling Back Prop

Write a function `def pool_backward(dA, A_prev, kernel_shape, stride=(1, 1), mode='max'):` that performs back propagation over a pooling layer of a neural network:

- `dA` is a numpy.ndarray of shape `(m, h_new, w_new, c_new)` containing the partial derivatives with respect to the output of the pooling layer
    - `m` is the number of examples
    - `h_new` is the height of the output
    - `w_new` is the width of the output
    - `c` is the number of channels
- `A_prev` is a numpy.ndarray of shape `(m, h_prev, w_prev, c)` containing the output of the previous layer
    - `h_prev` is the height of the previous layer
    - `w_prev` is the width of the previous layer
- `kernel_shape` is a tuple of `(kh, kw)` containing the size of the kernel for the pooling
    - `kh` is the kernel height
    - `kw` is the kernel width
- `stride` is a tuple of `(sh, sw)` containing the strides for the pooling
    - `sh` is the stride for the height
    - `sw` is the stride for the width
- mode is a string containing either `max` or `avg`, indicating whether to perform maximum or average pooling, respectively
- Returns: the partial derivatives with respect to the previous layer (`dA_prev`)

File: [3-pool_backward.py](3-pool_backward.py)
