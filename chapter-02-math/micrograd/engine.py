"""
Engine: Topological sort + backward pass for Value objects.
"""

from .value import Value


def topological_sort(root: Value):
    """Retorna lista de nós em ordem topológica (dependências primeiro)."""
    topo = []
    visited = set()

    def build(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)

    build(root)
    return topo


def backward(root: Value):
    """Executa backpropagation a partir do nó raiz."""
    topo = topological_sort(root)
    root.grad = 1.0
    for node in reversed(topo):
        node._backward()