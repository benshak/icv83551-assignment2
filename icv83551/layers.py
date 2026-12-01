from builtins import range
import numpy as np



def affine_forward(x, w, b):
    """Computes the forward pass for an affine (fully connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    out = x.reshape(x.shape[0], -1).dot(w) + b
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """Computes the backward pass for an affine (fully connected) layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    dx = dout.dot(w.T).reshape(x.shape)
    dw = x.reshape(x.shape[0], -1).T.dot(dout)
    db = np.sum(dout, axis=0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db




def relu_forward(x):
    """Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    out = None
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    out = np.maximum(0, x)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    dx = dout * (x > 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx



def softmax_loss(x, y):
    """Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None

    ###########################################################################
    # TODO: Copy over your solution from Assignment 1.                        #
    ###########################################################################
    N = x.shape[0]
    shifted = x - np.max(x, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    loss = -np.sum(np.log(probs[np.arange(N), y])) / N
    dx = probs.copy()
    dx[np.arange(N), y] -= 1
    dx /= N
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


def batchnorm_forward(x, gamma, beta, bn_param):
    """Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training we also keep an exponentially decaying running mean of the
    mean and variance of each feature, and these averages are used to normalize
    data at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7
    implementation of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param["mode"]
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)

    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    out, cache = None, None
    if mode == "train":
        #######################################################################
        # TODO: Implement the training-time forward pass for batch norm.      #
        # Use minibatch statistics to compute the mean and variance, use      #
        # these statistics to normalize the incoming data, and scale and      #
        # shift the normalized data using gamma and beta.                     #
        #                                                                     #
        # You should store the output in the variable out. Any intermediates  #
        # that you need for the backward pass should be stored in the cache   #
        # variable.                                                           #
        #                                                                     #
        # You should also use your computed sample mean and variance together #
        # with the momentum variable to update the running mean and running   #
        # variance, storing your result in the running_mean and running_var   #
        # variables.                                                          #
        #                                                                     #
        # Note that though you should be keeping track of the running         #
        # variance, you should normalize the data based on the standard       #
        # deviation (square root of variance) instead!                        #
        # Referencing the original paper (https://arxiv.org/abs/1502.03167)   #
        # might prove to be helpful.                                          #
        #######################################################################
        # Step 1: per-feature statistics of the current minibatch.
        # axis=0 runs over the N examples, so we get one value per feature.
        # np.var divides by N (not N-1), i.e. the uncorrected variance that
        # the batch norm paper uses.
        batch_mu = np.mean(x, axis=0)                       # shape (D,)
        batch_var = np.var(x, axis=0)                       # shape (D,)

        # Step 2: normalize every feature to zero mean and unit variance.
        # eps is added inside the square root so we never divide by zero
        # when a feature is constant across the batch.
        x_centered = x - batch_mu                           # shape (N, D)
        inv_std = 1.0 / np.sqrt(batch_var + eps)            # shape (D,)
        x_norm = x_centered * inv_std                       # shape (N, D)

        # Step 3: learnable scale (gamma) and shift (beta).
        # They let the network undo the normalization if that turns out to
        # be better for learning (gamma = std, beta = mean gives back x).
        out = gamma * x_norm + beta                         # shape (N, D)

        # Step 4: update the exponential moving averages that will be used
        # at test time instead of the batch statistics. A momentum of 0.9
        # means 90% of the old estimate is kept and 10% comes from this batch.
        running_mean = momentum * running_mean + (1.0 - momentum) * batch_mu
        running_var = momentum * running_var + (1.0 - momentum) * batch_var

        # Step 5: keep everything the backward pass will need, so it does
        # not have to recompute the statistics.
        cache = {
            "x_centered": x_centered,
            "x_norm": x_norm,
            "inv_std": inv_std,
            "gamma": gamma,
        }
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test-time forward pass for batch normalization. #
        # Use the running mean and variance to normalize the incoming data,   #
        # then scale and shift the normalized data using gamma and beta.      #
        # Store the result in the out variable.                               #
        #######################################################################
        # At test time we must not depend on the other images in the batch
        # (the batch may even hold a single image), so we normalize with the
        # running averages collected during training instead.
        x_norm = (x - running_mean) / np.sqrt(running_var + eps)  # (N, D)

        # Same learnable scale and shift as in training.
        out = gamma * x_norm + beta                               # (N, D)
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # Store the updated running means back into bn_param
    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    """Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    # Referencing the original paper (https://arxiv.org/abs/1502.03167)       #
    # might prove to be helpful.                                              #
    ###########################################################################
    # We walk the computation graph of the forward pass from the end back
    # to the start, one node at a time (chain rule at every node):
    #   x -> x_centered = x - mu -> var = mean(x_centered^2)
    #     -> inv_std = (var + eps)^(-1/2) -> x_norm = x_centered * inv_std
    #     -> out = gamma * x_norm + beta
    x_centered = cache["x_centered"]                    # shape (N, D)
    x_norm = cache["x_norm"]                            # shape (N, D)
    inv_std = cache["inv_std"]                          # shape (D,)
    gamma = cache["gamma"]                              # shape (D,)
    N = dout.shape[0]

    # Node: out = gamma * x_norm + beta
    # beta and gamma are shared by all N examples, so their gradients are
    # summed over the batch dimension.
    dbeta = np.sum(dout, axis=0)                        # shape (D,)
    dgamma = np.sum(dout * x_norm, axis=0)              # shape (D,)
    d_x_norm = dout * gamma                             # shape (N, D)

    # Node: x_norm = x_centered * inv_std
    # x_centered reaches the output through two paths (here, and through the
    # variance), so its gradient is accumulated in two parts.
    d_inv_std = np.sum(d_x_norm * x_centered, axis=0)   # shape (D,)
    d_x_centered = d_x_norm * inv_std                   # path 1, shape (N, D)

    # Node: inv_std = (var + eps)^(-1/2)
    # derivative of u^(-1/2) is -1/2 * u^(-3/2) = -1/2 * inv_std^3
    d_var = -0.5 * inv_std ** 3 * d_inv_std             # shape (D,)

    # Node: var = (1/N) * sum(x_centered^2)
    # d/dx_centered of that is 2 * x_centered / N  -> path 2
    d_x_centered += (2.0 / N) * x_centered * d_var      # shape (N, D)

    # Node: x_centered = x - mu, where mu = mean(x)
    # x gets the gradient directly, and every x also moves mu, which gives
    # back -(1/N) * sum(d_x_centered) to each element. Together that is
    # simply "subtract the per-feature mean of the gradient".
    dx = d_x_centered - np.mean(d_x_centered, axis=0)   # shape (N, D)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta




def batchnorm_backward_alt(dout, cache):
    """Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    #                                                                         #
    # After computing the gradient with respect to the centered inputs, you   #
    # should be able to compute gradients with respect to the inputs in a     #
    # single statement; our implementation fits on a single 80-character line.#
    ###########################################################################
    # Same result as batchnorm_backward, but instead of walking the graph we
    # use the closed form obtained by simplifying all the chain-rule terms
    # on paper. With g = dL/dx_norm = dout * gamma:
    #
    #   dx = inv_std * ( g - mean(g) - x_norm * mean(g * x_norm) )
    #
    # - "g" is the direct path,
    # - "- mean(g)" comes from x moving the batch mean,
    # - "- x_norm * mean(g * x_norm)" comes from x moving the batch variance.
    # The means are over the batch (axis=0), one value per feature.
    x_norm = cache["x_norm"]
    inv_std = cache["inv_std"]
    gamma = cache["gamma"]

    dbeta = dout.sum(axis=0)
    dgamma = (dout * x_norm).sum(axis=0)

    g = dout * gamma
    dx = inv_std * (g - g.mean(axis=0) - x_norm * (g * x_norm).mean(axis=0))
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta



def layernorm_forward(x, gamma, beta, ln_param):
    """Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################
    # Layer norm is batch norm "turned sideways": instead of computing the
    # statistics of each feature over the batch (axis=0), we compute the
    # statistics of each example over its own features (axis=1).
    # keepdims=True keeps them as column vectors of shape (N, 1) so they
    # broadcast correctly against x of shape (N, D).
    row_mu = np.mean(x, axis=1, keepdims=True)          # shape (N, 1)
    row_var = np.var(x, axis=1, keepdims=True)          # shape (N, 1)

    # Normalize each example (row) to zero mean and unit variance.
    x_centered = x - row_mu                             # shape (N, D)
    inv_std = 1.0 / np.sqrt(row_var + eps)              # shape (N, 1)
    x_norm = x_centered * inv_std                       # shape (N, D)

    # gamma and beta are still per feature, exactly as in batch norm.
    out = gamma * x_norm + beta                         # shape (N, D)

    # No running averages are needed: every example is normalized only with
    # its own statistics, so train and test time behave the same way.
    cache = {"x_norm": x_norm, "inv_std": inv_std, "gamma": gamma}
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def layernorm_backward(dout, cache):
    """Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    x_norm = cache["x_norm"]                            # shape (N, D)
    inv_std = cache["inv_std"]                          # shape (N, 1)
    gamma = cache["gamma"]                              # shape (D,)

    # gamma and beta are per feature and shared by all examples, so (just
    # like in batch norm) their gradients are summed over the batch axis.
    dbeta = np.sum(dout, axis=0)                        # shape (D,)
    dgamma = np.sum(dout * x_norm, axis=0)              # shape (D,)

    # For dx we reuse the closed-form batch norm gradient. The formula is
    # identical, only the direction of the averaging changes: the
    # statistics were taken over the features of each row, so the means
    # here are over axis=1 (with keepdims, to get shape (N, 1)).
    #   dx = inv_std * ( g - mean(g) - x_norm * mean(g * x_norm) )
    g = dout * gamma                                    # shape (N, D)
    g_avg = np.mean(g, axis=1, keepdims=True)           # shape (N, 1)
    proj = np.mean(g * x_norm, axis=1, keepdims=True)   # shape (N, 1)
    dx = inv_std * (g - g_avg - x_norm * proj)          # shape (N, D)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta



def dropout_forward(x, dropout_param):
    """Forward pass for inverted dropout.

    Note that this is different from the vanilla version of dropout.
    Here, p is the probability of keeping a neuron output, as opposed to
    the probability of dropping a neuron output.


    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We keep each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not
        in real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.
    """
    p, mode = dropout_param["p"], dropout_param["mode"]
    if "seed" in dropout_param:
        np.random.seed(dropout_param["seed"])

    mask = None
    out = None

    if mode == "train":
        #######################################################################
        # TODO: Implement training phase forward pass for inverted dropout.   #
        # Store the dropout mask in the mask variable.                        #
        #######################################################################
        # Every unit is kept with probability p (here p is the KEEP ratio).
        # "Inverted" dropout divides the kept units by p already now, during
        # training, so the expected value of every activation stays the same
        # as without dropout:  E[out] = p * (x / p) = x.
        # Thanks to that, nothing has to be rescaled at test time.
        keep = np.random.rand(*x.shape) < p             # True = unit survives
        mask = keep / p                                 # 0 or 1/p per unit
        out = x * mask
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test phase forward pass for inverted dropout.   #
        #######################################################################
        # At test time all units are used. Because the scaling was already
        # done during training (inverted dropout), the input passes as is.
        out = x
        #######################################################################
        #                            END OF YOUR CODE                         #
        #######################################################################

    cache = (dropout_param, mask)
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """Backward pass for inverted dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    dropout_param, mask = cache
    mode = dropout_param["mode"]

    dx = None
    if mode == "train":
        #######################################################################
        # TODO: Implement training phase backward pass for inverted dropout   #
        #######################################################################
        # out = x * mask is an elementwise product with a constant mask, so
        # the gradient flows only through the units that were kept, scaled
        # by the same 1/p. Dropped units get zero gradient.
        dx = dout * mask
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    elif mode == "test":
        dx = dout
    return dx




def conv_forward_naive(x, w, b, conv_param):
    """A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.

    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    stride, pad = conv_param["stride"], conv_param["pad"]

    # Output size from the formula seen in lecture: (W - K + 2P) / S + 1
    H_out = 1 + (H + 2 * pad - HH) // stride
    W_out = 1 + (W + 2 * pad - WW) // stride

    # Zero padding only on the two spatial axes (H and W), never on the batch
    # or channel axes. np.pad returns a new array, so x itself is untouched.
    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))

    out = np.zeros((N, F, H_out, W_out), dtype=x.dtype)

    # Slide the window over every output location (row r, column c).
    # Instead of looping also over images and filters, we handle all of
    # them at once: the window has shape (N, C, HH, WW), the filters have
    # shape (F, C, HH, WW), and tensordot multiplies and sums over the
    # shared axes C, HH, WW -> result of shape (N, F).
    for r in range(H_out):
        top = r * stride
        for c in range(W_out):
            left = c * stride
            window = x_padded[:, :, top:top + HH, left:left + WW]
            out[:, :, r, c] = np.tensordot(
                window, w, axes=([1, 2, 3], [1, 2, 3])) + b
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    x, w, b, conv_param = cache
    N, C, H, W = x.shape
    F, _, HH, WW = w.shape
    stride, pad = conv_param["stride"], conv_param["pad"]
    _, _, H_out, W_out = dout.shape

    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    dx_padded = np.zeros_like(x_padded)
    dw = np.zeros_like(w)

    # Every filter's bias was added to every output location of that
    # filter, in every image, so its gradient is the sum over N, H', W'.
    db = dout.sum(axis=(0, 2, 3))

    # We repeat the exact same sliding window as in the forward pass. At
    # location (r, c) the forward pass computed
    #     out[n, f, r, c] = sum( window[n] * w[f] ) + b[f]
    # so, by the chain rule:
    #   - w[f] receives   window[n] * dout[n, f, r, c]   (summed over n)
    #   - window[n] receives  w[f] * dout[n, f, r, c]    (summed over f)
    # Windows overlap when stride < filter size, which is why the input
    # gradient is ACCUMULATED with += rather than assigned.
    for r in range(H_out):
        top = r * stride
        for c in range(W_out):
            left = c * stride
            window = x_padded[:, :, top:top + HH, left:left + WW]  # (N,C,HH,WW)
            g = dout[:, :, r, c]                                    # (N, F)

            dw += np.tensordot(g, window, axes=([0], [0]))          # (F,C,HH,WW)
            dx_padded[:, :, top:top + HH, left:left + WW] += \
                np.tensordot(g, w, axes=([1], [0]))                 # (N,C,HH,WW)

    # The padded border was not part of the real input, so we cut it off.
    dx = dx_padded[:, :, pad:pad + H, pad:pad + W]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db



def max_pool_forward_naive(x, pool_param):
    """A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    N, C, H, W = x.shape
    ph, pw = pool_param["pool_height"], pool_param["pool_width"]
    stride = pool_param["stride"]

    H_out = 1 + (H - ph) // stride
    W_out = 1 + (W - pw) // stride
    out = np.empty((N, C, H_out, W_out), dtype=x.dtype)

    # For every output cell, take the largest value inside its window.
    # The max is taken over the two spatial axes only, so every image and
    # every channel is pooled separately (pooling has no parameters and
    # does not mix channels).
    for r in range(H_out):
        for c in range(W_out):
            patch = x[:, :, r * stride:r * stride + ph, c * stride:c * stride + pw]
            out[:, :, r, c] = patch.max(axis=(2, 3))
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    x, pool_param = cache
    N, C, H, W = x.shape
    ph, pw = pool_param["pool_height"], pool_param["pool_width"]
    stride = pool_param["stride"]
    _, _, H_out, W_out = dout.shape

    dx = np.zeros_like(x)

    # Max is like a switch: only the element that won the max affected the
    # output, so only it receives the upstream gradient, and all the other
    # elements in the window get 0.
    # We find the winner by comparing the window with its own maximum,
    # which gives a boolean mask with True at the winning position.
    for r in range(H_out):
        for c in range(W_out):
            rows = slice(r * stride, r * stride + ph)
            cols = slice(c * stride, c * stride + pw)
            patch = x[:, :, rows, cols]                           # (N,C,ph,pw)
            winner = patch == patch.max(axis=(2, 3), keepdims=True)
            dx[:, :, rows, cols] += winner * dout[:, :, r, c][:, :, None, None]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None

    ###########################################################################
    # TODO: Implement the forward pass for spatial batch normalization.       #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # In a conv layer each channel plays the role of one "feature", and every
    # pixel of every image is one more sample of that feature. So we move
    # the channel axis to the end and flatten everything else into rows:
    #   (N, C, H, W) -> (N, H, W, C) -> (N*H*W, C)
    # and then the ordinary batch norm computes one mean/var per channel.
    N, C, H, W = x.shape
    as_rows = x.transpose(0, 2, 3, 1).reshape(-1, C)
    out_rows, cache = batchnorm_forward(as_rows, gamma, beta, bn_param)

    # Undo the reshape and the transpose to get back to (N, C, H, W).
    out = out_rows.reshape(N, H, W, C).transpose(0, 3, 1, 2)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache



def spatial_batchnorm_backward(dout, cache):
    """Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial batch normalization.      #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # Same trick as in the forward pass: bring the upstream gradient to the
    # (N*H*W, C) layout, run the ordinary batch norm backward on it, and
    # restore the (N, C, H, W) layout at the end.
    N, C, H, W = dout.shape
    dout_rows = dout.transpose(0, 2, 3, 1).reshape(-1, C)
    dx_rows, dgamma, dbeta = batchnorm_backward_alt(dout_rows, cache)
    dx = dx_rows.reshape(N, H, W, C).transpose(0, 3, 1, 2)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta




def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """Computes the forward pass for spatial group normalization.
    
    In contrast to layer normalization, group normalization splits each entry in the data into G
    contiguous pieces, which it then normalizes independently. Per-feature shifting and scaling
    are then applied to the data, in a manner identical to that of batch normalization and layer
    normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None
    eps = gn_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the forward pass for spatial group normalization.       #
    # This will be extremely similar to the layer norm implementation.        #
    # In particular, think about how you could transform the matrix so that   #
    # the bulk of the code is similar to both train-time batch normalization  #
    # and layer normalization!                                                #
    ###########################################################################
    N, C, H, W = x.shape

    # Split the C channels of every image into G groups of C // G channels:
    #   (N, C, H, W) -> (N, G, C // G, H, W)
    # Each (image, group) pair is normalized on its own, over all of its
    # channels and pixels - i.e. over axes 2, 3, 4. With G = 1 this is
    # exactly layer norm, and with G = C it is instance norm.
    grouped = x.reshape(N, G, C // G, H, W)
    group_axes = (2, 3, 4)

    grp_mu = grouped.mean(axis=group_axes, keepdims=True)     # (N, G, 1, 1, 1)
    grp_var = grouped.var(axis=group_axes, keepdims=True)     # (N, G, 1, 1, 1)
    inv_std = 1.0 / np.sqrt(grp_var + eps)                    # (N, G, 1, 1, 1)
    x_norm = ((grouped - grp_mu) * inv_std).reshape(N, C, H, W)

    # gamma and beta have shape (1, C, 1, 1): one scale and shift per channel,
    # broadcast over the batch and over all pixels.
    out = gamma * x_norm + beta

    cache = {"x_norm": x_norm, "inv_std": inv_std, "gamma": gamma, "G": G}
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial group normalization.      #
    # This will be extremely similar to the layer norm implementation.        #
    ###########################################################################
    N, C, H, W = dout.shape
    x_norm, inv_std = cache["x_norm"], cache["inv_std"]
    gamma, G = cache["gamma"], cache["G"]

    # gamma/beta are per channel, shared by all images and all pixels, so we
    # sum over axes 0, 2, 3 and keep the (1, C, 1, 1) shape.
    dbeta = dout.sum(axis=(0, 2, 3), keepdims=True)
    dgamma = (dout * x_norm).sum(axis=(0, 2, 3), keepdims=True)

    # Same closed-form gradient as in layer norm, just with the averages
    # taken over the members of each group (axes 2, 3, 4 of the grouped view):
    #   dx = inv_std * ( g - mean(g) - x_norm * mean(g * x_norm) )
    group_axes = (2, 3, 4)
    g = (dout * gamma).reshape(N, G, C // G, H, W)
    xn = x_norm.reshape(N, G, C // G, H, W)
    g_avg = g.mean(axis=group_axes, keepdims=True)
    proj = (g * xn).mean(axis=group_axes, keepdims=True)
    dx = (inv_std * (g - g_avg - xn * proj)).reshape(N, C, H, W)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta
