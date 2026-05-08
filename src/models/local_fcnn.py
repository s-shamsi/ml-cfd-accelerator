"""
Local Fully Convolutional Neural Network (LocalFCNN).

Implements the architecture described in §6.1 of the TUM DI-Lab report:
  - First layer: spatial convolution of kernel size k×k (k∈{3,5})
    capturing a local neighbourhood of the flow field.
  - Subsequent layers: 1×1 convolutions (pointwise MLPs) that do not
    extend the receptive field.
  - Output: scalar field (effective viscosity) or 2-channel field (residual).

The architecture is equivalent to sliding a fixed-width MLP over the grid,
which enforces spatial translation invariance and locality.

Automatic differentiation is implemented via standard backpropagation
in pure NumPy for full transparency and framework independence.

Reference:
  TUM DI-Lab 2021, §6.1.
  Bar-Sinai et al. PNAS 2019 (local CNN for coarse-grained PDE solving).
"""

import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(x.dtype)


def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def leaky_relu_grad(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0, 1.0, alpha)


# ---------------------------------------------------------------------------
# Convolution layer
# ---------------------------------------------------------------------------

class Conv2DLayer:
    """
    2-D convolution layer with circular / zero padding.

    Parameters
    ----------
    in_channels  : number of input feature channels
    out_channels : number of output feature channels
    kernel_size  : k (kernel is k×k)
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, padding: str = 'same',
                 use_bias: bool = True, rng: np.random.Generator | None = None):
        if rng is None:
            rng = np.random.default_rng(42)
        self.k = kernel_size
        self.ic = in_channels
        self.oc = out_channels
        self.padding = padding

        # Glorot uniform initialisation
        fan_in = in_channels * kernel_size ** 2
        fan_out = out_channels * kernel_size ** 2
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        self.W = rng.uniform(-limit, limit, (oc := out_channels, ic := in_channels,
                                              kernel_size, kernel_size))
        self.b = np.zeros(out_channels) if use_bias else None

        # Cache for backward pass
        self._cache: dict = {}

    @property
    def params(self):
        return {'W': self.W, 'b': self.b}

    def param_count(self) -> int:
        n = self.W.size
        if self.b is not None:
            n += self.b.size
        return n

    def _pad(self, x: np.ndarray) -> np.ndarray:
        """Zero-pad input (N, C, H, W) by k//2 on each spatial side."""
        if self.padding == 'same' and self.k > 1:
            p = self.k // 2
            return np.pad(x, ((0,0),(0,0),(p,p),(p,p)), mode='constant')
        return x

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        x : (N, C_in, H, W)

        Returns
        -------
        out : (N, C_out, H, W)
        """
        N, C, H, W = x.shape
        x_pad = self._pad(x)
        out = np.zeros((N, self.oc, H, W), dtype=x.dtype)
        for kh in range(self.k):
            for kw in range(self.k):
                # slice of x_pad that aligns with the output
                x_slice = x_pad[:, :, kh:kh+H, kw:kw+W]   # (N, C, H, W)
                # W[oc, ic, kh, kw] → broadcast (N, oc, H, W)
                out += np.einsum('nchw,oc->nohw', x_slice, self.W[:, :, kh, kw])
        if self.b is not None:
            out += self.b[None, :, None, None]
        self._cache = {'x': x, 'x_pad': x_pad}
        return out

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Parameters
        ----------
        dout : (N, C_out, H, W)

        Returns
        -------
        dx    : (N, C_in, H, W)
        grads : dict of parameter gradients
        """
        x = self._cache['x']
        x_pad = self._cache['x_pad']
        N, C, H, W = x.shape

        dW = np.zeros_like(self.W)
        dx_pad = np.zeros_like(x_pad)

        for kh in range(self.k):
            for kw in range(self.k):
                x_slice = x_pad[:, :, kh:kh+H, kw:kw+W]
                # dW[oc, ic, kh, kw] = sum over N,H,W of dout * x_slice
                dW[:, :, kh, kw] = np.einsum('nohw,nchw->oc', dout, x_slice)
                # dx_pad
                dx_pad[:, :, kh:kh+H, kw:kw+W] += np.einsum(
                    'nohw,oc->nchw', dout, self.W[:, :, kh, kw])

        p = self.k // 2 if self.padding == 'same' and self.k > 1 else 0
        if p > 0:
            dx = dx_pad[:, :, p:-p, p:-p]
        else:
            dx = dx_pad

        grads = {'W': dW}
        if self.b is not None:
            grads['b'] = dout.sum(axis=(0, 2, 3))
        return dx, grads


# ---------------------------------------------------------------------------
# LocalFCNN – the full model
# ---------------------------------------------------------------------------

class LocalFCNN:
    """
    Local Fully-Convolutional Neural Network as described in TUM §6.1.

    Architecture
    ------------
    Input  : (N, d_in, H, W)   flow field (cell-centred u- and v-components)
    Layer 1: Conv2D(k×k)       captures local k×k neighbourhood
    Layers 2..L: Conv2D(1×1)   pointwise MLP, no additional receptive field
    Output : (N, d_out, H, W)  correction field

    d_out = 1  → effective viscosity model (scalar field)
    d_out = 2  → residual force model      (vector field)
    """

    def __init__(self, d_in: int = 2, d_out: int = 1,
                 kernel_size: int = 3, n_features: int = 8,
                 n_hidden_layers: int = 3,
                 activation: str = 'relu',
                 seed: int = 42):
        rng = np.random.default_rng(seed)
        self.layers: list[Conv2DLayer] = []
        self.activation = relu if activation == 'relu' else leaky_relu
        self.activation_grad = relu_grad if activation == 'relu' else leaky_relu_grad

        # First layer: k×k spatial convolution
        self.layers.append(Conv2DLayer(d_in, n_features, kernel_size,
                                       padding='same', rng=rng))
        # Hidden 1×1 layers
        for _ in range(n_hidden_layers - 1):
            self.layers.append(Conv2DLayer(n_features, n_features, 1,
                                           rng=rng))
        # Output 1×1 layer (no activation)
        self.layers.append(Conv2DLayer(n_features, d_out, 1, rng=rng))

        self._pre_activations: list[np.ndarray] = []  # cache for backprop
        self._activations: list[np.ndarray] = []

    def param_count(self) -> int:
        return sum(l.param_count() for l in self.layers)

    def get_params(self) -> list[dict]:
        return [l.params for l in self.layers]

    def set_params(self, param_list: list[dict]):
        for layer, params in zip(self.layers, param_list):
            layer.W = params['W'].copy()
            if layer.b is not None and 'b' in params:
                layer.b = params['b'].copy()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        x : (N, d_in, H, W) or (d_in, H, W) — flow field on cell-centred grid.

        Returns
        -------
        out : (N, d_out, H, W) — correction field.
        """
        if x.ndim == 3:
            x = x[np.newaxis]                      # add batch dim
            squeeze = True
        else:
            squeeze = False

        self._pre_activations = []
        self._activations = [x]
        h = x

        for i, layer in enumerate(self.layers):
            z = layer.forward(h)
            self._pre_activations.append(z)
            if i < len(self.layers) - 1:           # hidden layers: activate
                h = self.activation(z)
            else:                                   # output layer: linear
                h = z
            self._activations.append(h)

        if squeeze:
            return h[0]
        return h

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, dL_dout: np.ndarray) -> list[dict]:
        """
        Backpropagate loss gradient through all layers.

        Parameters
        ----------
        dL_dout : gradient of loss w.r.t. network output, same shape as output.

        Returns
        -------
        grads_list : list of gradient dicts per layer (same order as layers)
        """
        if dL_dout.ndim == 3:
            dL_dout = dL_dout[np.newaxis]

        delta = dL_dout
        grads_list = []

        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            z = self._pre_activations[i]

            # Apply activation gradient (output layer is linear, skip)
            if i < len(self.layers) - 1:
                delta = delta * self.activation_grad(z)

            dx, grads = layer.backward(delta)
            grads_list.insert(0, grads)
            delta = dx

        return grads_list

    # ------------------------------------------------------------------
    # Gradient-descent update
    # ------------------------------------------------------------------

    def update_params(self, grads_list: list[dict],
                      lr: float = 1e-3,
                      clip_norm: float | None = 0.001,
                      method: str = 'adam',
                      t: int = 1):
        """
        Update network parameters given computed gradients.

        Parameters
        ----------
        grads_list : output of backward()
        lr         : learning rate
        clip_norm  : layer-wise gradient clipping threshold (as in TUM §9)
        method     : 'sgd' | 'adam'
        t          : current iteration (for Adam bias correction)
        """
        if not hasattr(self, '_m_list'):              # Adam moments
            self._m_list = [{k: np.zeros_like(v) for k, v in l.params.items()
                             if v is not None}
                            for l in self.layers]
            self._mv_list = [{k: np.zeros_like(v) for k, v in l.params.items()
                              if v is not None}
                             for l in self.layers]

        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for i, (layer, grads) in enumerate(zip(self.layers, grads_list)):
            for key in ('W', 'b'):
                if key not in grads or getattr(layer, key, None) is None:
                    continue
                g = grads[key]

                # Layer-wise gradient clipping (TUM §9)
                if clip_norm is not None:
                    gnorm = np.linalg.norm(g)
                    if gnorm > clip_norm:
                        g = g * clip_norm / (gnorm + 1e-12)

                if method == 'adam':
                    self._m_list[i][key] = (beta1 * self._m_list[i][key]
                                            + (1 - beta1) * g)
                    self._mv_list[i][key] = (beta2 * self._mv_list[i][key]
                                             + (1 - beta2) * g ** 2)
                    m_hat = self._m_list[i][key] / (1 - beta1 ** t)
                    v_hat = self._mv_list[i][key] / (1 - beta2 ** t)
                    delta_p = lr * m_hat / (np.sqrt(v_hat) + eps)
                else:
                    delta_p = lr * g

                if key == 'W':
                    layer.W -= delta_p
                else:
                    layer.b -= delta_p
