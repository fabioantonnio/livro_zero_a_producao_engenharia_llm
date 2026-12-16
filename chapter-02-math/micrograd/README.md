# Micrograd

Micro-autograd engine estilo Andrej Karpathy para entender reverse-mode AD por dentro.

## Estrutura

```
micrograd/
├── value.py          # Classe Value: scalar com grad, backward()
├── nn.py             # Neuron, Layer, MLP usando Value
├── engine.py         # Topological sort + backward pass
├── test_micrograd.py # Testes contra PyTorch
├── demo.ipynb        # Visualização de computational graph
└── README.md
```

## API Mínima (`value.py`)

```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __add__(self, other): ...
    def __mul__(self, other): ...
    def __pow__(self, other): ...
    def relu(self): ...
    def backward(self): ...  # Topological sort + chain rule

# Permite: a = Value(2); b = Value(3); c = a*b + a; c.backward()
```

## Como Executar os Testes

```bash
cd chapter-02-math/micrograd
python test_micrograd.py
```

## Critérios de Sucesso

- ✅ `Value` suporta `+`, `*`, `**`, `relu()`, `/` (via `* other**-1`)
- ✅ `backward()` computa gradientes corretos (validado contra PyTorch)
- ✅ `Neuron`, `Layer`, `MLP` funcionam com `Value`
- ✅ Treina classificador 2D (moons/circles) e plota decision boundary

## Exemplo de Uso

```python
from value import Value

a = Value(2.0)
b = Value(3.0)
c = a * b + a
c.backward()

print(f"c.data = {c.data}")   # 8.0
print(f"a.grad = {a.grad}")  # 4.0 (dc/da = b + 1 = 4)
print(f"b.grad = {b.grad}")  # 2.0 (dc/db = a = 2)
```