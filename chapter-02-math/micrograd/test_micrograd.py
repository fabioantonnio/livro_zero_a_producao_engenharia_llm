"""
Testes contra PyTorch para validar o micrograd.
"""

import torch
import numpy as np
from value import Value
from nn import MLP
from engine import backward


def test_value_operations():
    """Testa operações básicas do Value contra PyTorch."""
    # Teste soma
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    c.backward()
    assert c.data == 5.0
    assert a.grad == 1.0
    assert b.grad == 1.0

    # Teste multiplicação
    a = Value(2.0)
    b = Value(3.0)
    c = a * b
    c.backward()
    assert c.data == 6.0
    assert a.grad == 3.0
    assert b.grad == 2.0

    # Teste power
    a = Value(2.0)
    c = a ** 3
    c.backward()
    assert c.data == 8.0
    assert abs(a.grad - 12.0) < 1e-6  # 3 * 2^2 = 12

    # Teste relu
    a = Value(-1.0)
    c = a.relu()
    c.backward()
    assert c.data == 0.0
    assert a.grad == 0.0

    a = Value(1.0)
    c = a.relu()
    c.backward()
    assert c.data == 1.0
    assert a.grad == 1.0

    print("✅ test_value_operations passou")


def test_against_pytorch():
    """Compara micrograd com PyTorch autograd."""
    np.random.seed(42)
    torch.manual_seed(42)

    # Dados
    x_vals = [Value(np.random.randn()) for _ in range(3)]
    x_torch = [torch.tensor(v.data, requires_grad=True) for v in x_vals]

    # Pesos micrograd
    w_vals = [Value(np.random.randn()) for _ in range(3)]
    b_val = Value(np.random.randn())

    # Pesos PyTorch
    w_torch = [torch.tensor(v.data, requires_grad=True) for v in w_vals]
    b_torch = torch.tensor(b_val.data, requires_grad=True)

    # Forward micrograd
    out = sum(wi * xi for wi, xi in zip(w_vals, x_vals)) + b_val
    out.backward()

    # Forward PyTorch
    out_torch = sum(wi * xi for wi, xi in zip(w_torch, x_torch)) + b_torch
    out_torch.backward()

    # Comparar valores
    assert abs(out.data - out_torch.item()) < 1e-6, f"Forward diff: {out.data} vs {out_torch.item()}"

    # Comparar gradientes
    for i in range(3):
        assert abs(x_vals[i].grad - x_torch[i].grad.item()) < 1e-6, f"x grad diff {i}"
        assert abs(w_vals[i].grad - w_torch[i].grad.item()) < 1e-6, f"w grad diff {i}"
    assert abs(b_val.grad - b_torch.grad.item()) < 1e-6, "b grad diff"

    print("✅ test_against_pytorch passou")


def test_mlp():
    """Testa que o MLP funciona e produz output com shape correto."""
    model = MLP(nin=3, nouts=[4, 2])
    x = [Value(np.random.randn()) for _ in range(3)]
    out = model(x)

    assert len(out) == 2, f"Esperado 2 outputs, obtido {len(out)}"
    for o in out:
        assert isinstance(o, Value)

    # Backward
    loss = out[0] + out[1]
    loss.backward()

    # Verificar que todos os parâmetros têm gradiente
    for p in model.parameters():
        assert p.grad is not None  # garante que o gradiente foi computado

    print("✅ test_mlp passou")


if __name__ == "__main__":
    test_value_operations()
    test_against_pytorch()
    test_mlp()
    print("\n🎉 Todos os testes do micrograd passaram!")