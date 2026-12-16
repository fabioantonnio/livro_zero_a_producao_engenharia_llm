"""
Convolução 2D do zero: forward + backward (im2col + col2im)
Validação contra nn.Conv2d
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(42)
torch.manual_seed(42)

# ---------------------------------------------------------
# 1. IM2COL: Transforma convolução em multiplicação matricial
# ---------------------------------------------------------
def im2col_np(x: np.ndarray, kernel_h: int, kernel_w: int,
              stride: int = 1, padding: int = 0, dilation: int = 1) -> np.ndarray:
    """
    x: (B, C, H, W)
    Retorna: (B, C*kH*kW, H_out*W_out) -- cada coluna = patch achatado
    """
    B, C, H, W = x.shape

    # Padding
    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode='constant')
    else:
        x_pad = x

    H_pad, W_pad = x_pad.shape[2], x_pad.shape[3]
    H_out = (H_pad - dilation * (kernel_h - 1) - 1) // stride + 1
    W_out = (W_pad - dilation * (kernel_w - 1) - 1) // stride + 1

    # Índices para extrair patches (vectorized)
    i0 = np.repeat(np.arange(kernel_h), kernel_w)
    i0 = i0 * dilation
    i1 = stride * np.repeat(np.arange(H_out), W_out)
    j0 = np.tile(np.arange(kernel_w), kernel_h)
    j0 = j0 * dilation
    j1 = stride * np.tile(np.arange(W_out), H_out)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    # Extrair patches: (B, C, kH*kW, H_out*W_out)
    cols = x_pad[:, :, i, j]
    # Reshape: (B, C*kH*kW, H_out*W_out)
    cols = cols.transpose(0, 1, 3, 2).reshape(B, C * kernel_h * kernel_w, -1)
    return cols, (H_out, W_out)

def col2im_np(cols: np.ndarray, x_shape: tuple, kernel_h: int, kernel_w: int,
              stride: int = 1, padding: int = 0, dilation: int = 1) -> np.ndarray:
    """
    Inverso de im2col: soma gradientes sobrepostos (backward)
    """
    B, C, H, W = x_shape
    H_pad = H + 2 * padding
    W_pad = W + 2 * padding
    x_pad = np.zeros((B, C, H_pad, W_pad), dtype=cols.dtype)

    H_out = (H_pad - dilation * (kernel_h - 1) - 1) // stride + 1
    W_out = (W_pad - dilation * (kernel_w - 1) - 1) // stride + 1

    i0 = np.repeat(np.arange(kernel_h), kernel_w) * dilation
    i1 = stride * np.repeat(np.arange(H_out), W_out)
    j0 = np.tile(np.arange(kernel_w), kernel_h) * dilation
    j1 = stride * np.tile(np.arange(W_out), H_out)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    # Reshape cols de volta
    cols_reshaped = cols.reshape(B, C, -1, kernel_h * kernel_w).transpose(0, 1, 3, 2)

    # Accumulate (np.add.at para índices repetidos)
    np.add.at(x_pad, (slice(None), slice(None), i, j), cols_reshaped)

    if padding > 0:
        return x_pad[:, :, padding:-padding, padding:-padding]
    return x_pad

# ---------------------------------------------------------
# 2. CONVOLUÇÃO FORWARD (NumPy)
# ---------------------------------------------------------
def conv2d_forward_np(x: np.ndarray, w: np.ndarray, b: np.ndarray,
                      stride: int = 1, padding: int = 0, dilation: int = 1) -> tuple:
    """
    x: (B, C_in, H, W)
    w: (C_out, C_in, kH, kW)
    b: (C_out,)
    Retorna: (out, cache)
    """
    B, C_in, H, W = x.shape
    C_out, _, kH, kW = w.shape

    # im2col
    x_col, (H_out, W_out) = im2col_np(x, kH, kW, stride, padding, dilation)
    # w: (C_out, C_in*kH*kW)
    w_row = w.reshape(C_out, -1)

    # Multiplicação matricial
    out = np.matmul(w_row[None, :, :], x_col) + b.reshape(1, -1, 1)
    out = out.reshape(B, C_out, H_out, W_out)

    cache = (x, w, b, stride, padding, dilation, x_col, (H_out, W_out))
    return out, cache

# ---------------------------------------------------------
# 3. CONVOLUÇÃO BACKWARD (NumPy)
# ---------------------------------------------------------
def conv2d_backward_np(dout: np.ndarray, cache: tuple) -> tuple:
    """
    dout: (B, C_out, H_out, W_out)
    Retorna: (dx, dw, db)
    """
    x, w, b, stride, padding, dilation, x_col, (H_out, W_out) = cache
    B, C_in, H, W = x.shape
    C_out, _, kH, kW = w.shape

    # db: soma sobre batch e espacial
    db = np.sum(dout, axis=(0, 2, 3))

    # dw: dout @ x_col^T
    dout_flat = dout.reshape(B, C_out, -1)
    dw = np.matmul(dout_flat, x_col.transpose(0, 2, 1))
    dw = np.sum(dw, axis=0).reshape(C_out, C_in, kH, kW)

    # dx: w^T @ dout -> col2im
    w_row = w.reshape(C_out, -1)
    dx_col = np.matmul(w_row.T, dout_flat)
    dx = col2im_np(dx_col, x.shape, kH, kW, stride, padding, dilation)

    return dx, dw, db

# ---------------------------------------------------------
# 4. VALIDAÇÃO CONTRA PYTORCH
# ---------------------------------------------------------
def test_conv2d():
    B, C_in, H, W = 2, 3, 32, 32
    C_out, kH, kW = 16, 3, 3
    stride, padding, dilation = 1, 1, 1

    x_np = np.random.randn(B, C_in, H, W).astype(np.float32)
    w_np = np.random.randn(C_out, C_in, kH, kW).astype(np.float32)
    b_np = np.random.randn(C_out).astype(np.float32)

    out_np, cache = conv2d_forward_np(x_np, w_np, b_np, stride, padding, dilation)

    x_t = torch.from_numpy(x_np).requires_grad_(True)
    w_t = torch.from_numpy(w_np).requires_grad_(True)
    b_t = torch.from_numpy(b_np).requires_grad_(True)

    out_t = F.conv2d(x_t, w_t, b_t, stride=stride, padding=padding, dilation=dilation)

    fwd_diff = np.abs(out_np - out_t.detach().numpy()).max()
    print(f"Forward max diff: {fwd_diff:.2e}")
    assert fwd_diff < 1e-5, "Forward mismatch!"

    dout_np = np.random.randn(*out_np.shape).astype(np.float32)
    dx_np, dw_np, db_np = conv2d_backward_np(dout_np, cache)

    dout_t = torch.from_numpy(dout_np)
    out_t.backward(dout_t)

    dx_diff = np.abs(dx_np - x_t.grad.numpy()).max()
    dw_diff = np.abs(dw_np - w_t.grad.numpy()).max()
    db_diff = np.abs(db_np - b_t.grad.numpy()).max()

    print(f"dx max diff: {dx_diff:.2e}")
    print(f"dw max diff: {dw_diff:.2e}")
    print(f"db max diff: {db_diff:.2e}")

    assert dx_diff < 1e-4, "dx mismatch!"
    assert dw_diff < 1e-4, "dw mismatch!"
    assert db_diff < 1e-5, "db mismatch!"

    print("✅ Convolução NumPy ≈ PyTorch validada!")

if __name__ == '__main__':
    test_conv2d()