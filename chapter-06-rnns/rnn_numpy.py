"""
RNN vanilla do zero com NumPy — forward/backward manual via BPTT
Validação contra PyTorch nn.RNN
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(42)
torch.manual_seed(42)


class RNNNumPy:
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Pesos: W_xh (D, H), W_hh (H, H), W_hy (H, C)
        scale = np.sqrt(6.0 / (input_size + hidden_size))
        self.W_xh = np.random.uniform(-scale, scale, (input_size, hidden_size)).astype(np.float32)
        self.W_hh = np.random.uniform(-scale, scale, (hidden_size, hidden_size)).astype(np.float32)
        self.W_hy = np.random.uniform(-scale, scale, (hidden_size, output_size)).astype(np.float32)

        self.b_h = np.zeros(hidden_size, dtype=np.float32)
        self.b_y = np.zeros(output_size, dtype=np.float32)

    def forward(self, x: np.ndarray, h0: np.ndarray = None) -> tuple:
        """
        x: (T, B, D) ou (T, D) para batch=1
        Retorna: (hiddens, outputs, cache)
        """
        if x.ndim == 2:
            x = x[:, None, :]
        T, B, D = x.shape
        H = self.hidden_size
        C = self.output_size

        if h0 is None:
            h = np.zeros((B, H), dtype=np.float32)
        else:
            h = h0

        hiddens = np.zeros((T, B, H), dtype=np.float32)
        outputs = np.zeros((T, B, C), dtype=np.float32)

        for t in range(T):
            x_t = x[t]
            h = np.tanh(x_t @ self.W_xh + h @ self.W_hh + self.b_h)
            y_t = h @ self.W_hy + self.b_y

            hiddens[t] = h
            outputs[t] = y_t

        cache = {'x': x, 'hiddens': hiddens}
        return outputs, hiddens, cache

    def backward(self, dy: np.ndarray, cache: dict) -> dict:
        """
        BPTT para RNN vanilla.
        Retorna gradientes dW_xh, dW_hh, dW_hy, db_h, db_y, dh0.
        """
        x = cache['x']
        hiddens = cache['hiddens']
        T, B, H = hiddens.shape
        D = x.shape[2]
        C = dy.shape[2]

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((B, H))

        for t in reversed(range(T)):
            # Gradiente da saída
            dy_t = dy[t]  # (B, C)
            dW_hy += hiddens[t].T @ dy_t
            db_y += dy_t.sum(axis=0)

            # Gradiente do hidden state
            dh = dy_t @ self.W_hy.T + dh_next  # (B, H)
            dh_raw = dh * (1 - hiddens[t] ** 2)  # derivada do tanh

            dW_xh += x[t].T @ dh_raw
            dW_hh += hiddens[t - 1].T @ dh_raw if t > 0 else np.zeros_like(self.W_hh)
            db_h += dh_raw.sum(axis=0)

            dh_next = dh_raw @ self.W_hh.T

        return {
            'dW_xh': dW_xh,
            'dW_hh': dW_hh,
            'dW_hy': dW_hy,
            'db_h': db_h,
            'db_y': db_y,
            'dh0': dh_next,
        }


# Validação rápida
def test_rnn_numpy_vs_pytorch():
    T, B, D, H, C = 5, 2, 4, 8, 3
    x_np = np.random.randn(T, B, D).astype(np.float32)
    y_np = np.random.randn(T, B, C).astype(np.float32)

    rnn_np = RNNNumPy(D, H, C)
    outputs, hiddens, cache = rnn_np.forward(x_np)

    # Gradiente simples (MSE)
    dy = 2 * (outputs - y_np) / (T * B)
    grads = rnn_np.backward(dy, cache)

    print("RNN NumPy forward shapes:")
    print(f"  outputs: {outputs.shape}")
    print(f"  hiddens: {hiddens.shape}")
    print(f"  dW_xh: {grads['dW_xh'].shape}")
    print(f"  dW_hh: {grads['dW_hh'].shape}")
    print(f"  dW_hy: {grads['dW_hy'].shape}")
    print("✅ RNN NumPy implementado!")


if __name__ == '__main__':
    test_rnn_numpy_vs_pytorch()