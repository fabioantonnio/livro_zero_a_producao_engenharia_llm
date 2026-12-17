"""
KV-Cache Optimization Techniques
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import math


# ---------------------------------------------------------
# PAGEDATTENTION KERNEL (Conceito)
# ---------------------------------------------------------
@dataclass
class KVBlock:
    """Bloco de KV-Cache"""
    keys: torch.Tensor    # (block_size, num_heads, head_dim)
    values: torch.Tensor  # (block_size, num_heads, head_dim)
    block_id: int
    ref_count: int = 0


class PagedKVCache:
    """
    Paged KV-Cache Implementation
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        block_size: int = 16,
        num_blocks: int = 8192,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.device = device

        # Aloca blocos para cada layer
        self.blocks = []
        for _ in range(num_layers):
            keys = torch.zeros(
                num_blocks, block_size, num_heads, head_dim,
                dtype=dtype, device=device
            )
            values = torch.zeros(
                num_blocks, block_size, num_heads, head_dim,
                dtype=dtype, device=device
            )
            self.blocks.append((keys, values))

        # Free list de blocos
        self.free_blocks = list(range(num_blocks))
        self.allocated: Dict[int, List[int]] = {}  # seq_id -> [block_ids]

    def allocate(self, seq_id: int, num_tokens: int) -> List[int]:
        """Aloca blocos para uma sequência"""
        num_blocks = math.ceil(num_tokens / self.block_size)
        if len(self.free_blocks) < num_blocks:
            raise RuntimeError("KV-Cache OOM")

        blocks = self.free_blocks[:num_blocks]
        self.free_blocks = self.free_blocks[num_blocks:]
        self.allocated[seq_id] = blocks
        return blocks

    def free(self, seq_id: int):
        """Libera blocos de uma sequência"""
        if seq_id in self.allocated:
            self.free_blocks.extend(self.allocated.pop(seq_id))

    def get_kv(self, seq_id: int, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Recupera KV para uma sequência em uma layer"""
        blocks = self.allocated[seq_id]
        keys_list, values_list = [], []

        for b in blocks:
            k, v = self.blocks[layer_idx]
            keys_list.append(k[b])
            values_list.append(v[b])

        return torch.cat(keys_list, dim=0), torch.cat(values_list, dim=0)


# ---------------------------------------------------------
# KV-CACHE QUANTIZATION (FP8/INT8)
# ---------------------------------------------------------
class QuantizedKVCache:
    """
    Quantized KV-Cache (FP8/INT8)
    Reduz memória 2-4x
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        block_size: int = 16,
        num_blocks: int = 8192,
        dtype: torch.dtype = torch.float8_e4m3fn,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.device = device

        # Aloca blocos quantizados
        self.blocks = []
        for _ in range(num_layers):
            keys = torch.zeros(
                num_blocks, block_size, num_heads, head_dim,
                dtype=dtype, device=device
            )
            values = torch.zeros(
                num_blocks, block_size, num_heads, head_dim,
                dtype=dtype, device=device
            )
            self.blocks.append((keys, values))

        self.free_blocks = list(range(num_blocks))
        self.allocated: Dict[int, List[int]] = {}

        # Scales para dequantização por layer
        self.key_scales = torch.ones(self.num_layers, device=self.device)
        self.value_scales = torch.ones(self.num_layers, device=self.device)

    def quantize_kv(
        self, keys: torch.Tensor, values: torch.Tensor, layer_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantiza KV para FP8/INT8 com scaling por tensor
        """
        # Keys
        k_max = keys.abs().max()
        k_scale = k_max / 240.0  # FP8 E4M3 max valor aproximado
        self.key_scales[layer_idx] = k_scale
        q_keys = (keys / k_scale).to(self.dtype)

        # Values
        v_max = values.abs().max()
        v_scale = v_max / 240.0
        self.value_scales[layer_idx] = v_scale
        q_values = (values / v_scale).to(self.dtype)

        return q_keys, q_values

    def dequantize_kv(
        self,
        q_keys: torch.Tensor,
        q_values: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dequantiza KV para computação de atenção"""
        k_scale = self.key_scales[layer_idx]
        v_scale = self.value_scales[layer_idx]
        keys = q_keys.float() * k_scale
        values = q_values.float() * v_scale
        return keys, values


# ---------------------------------------------------------
# SLIDING WINDOW KV-CACHE
# ---------------------------------------------------------
class SlidingWindowKVCache:
    """
    Sliding Window KV-Cache
    Mantém apenas os últimos W tokens
    """

    def __init__(self, window_size: int = 4096, *args, **kwargs):
        self.window_size = window_size
        self.cache = PagedKVCache(*args, **kwargs)

    def append(
        self,
        seq_id: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
    ):
        """Adiciona novos tokens, evictando antigos se exceder a janela"""
        current_len = self.get_seq_len(seq_id)

        if current_len + new_keys.size(1) > self.window_size:
            # Evict oldest tokens
            evict = current_len + new_keys.size(1) - self.window_size
            self._evict_oldest(seq_id, evict)

        # Append new
        self._append_kv(seq_id, new_keys, new_values)

    def _append_kv(
        self,
        seq_id: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
    ):
        """Adiciona novos tokens ao KV-Cache paginado"""
        blocks = self.cache.allocated.get(seq_id, [])
        current_len = self.get_seq_len(seq_id)

        if not blocks:
            blocks = self.cache.allocate(seq_id, current_len + new_keys.size(1))
            self.cache.allocated[seq_id] = blocks

        # Simplified: write to existing blocks
        offset_in_block = current_len % self.cache.block_size
        block_idx = blocks[0] if blocks else None
        if block_idx is not None:
            k, v = self.cache.blocks[0]  # Simplified: use first layer
            k[current_len : current_len + new_keys.size(1)] = new_keys
            v[current_len : current_len + new_values.size(1)] = new_values

    def _evict_oldest(self, seq_id: int, num_tokens: int):
        """Evict oldest tokens from sequence"""
        current_len = self.get_seq_len(seq_id)
        new_len = current_len - num_tokens
        self.cache.free(seq_id)
        if new_len > 0:
            self.cache.allocate(seq_id, new_len)

    def get_seq_len(self, seq_id: int) -> int:
        """Retorna o tamanho atual da sequência"""
        if seq_id in self.cache.allocated:
            return len(self.cache.allocated[seq_id]) * self.cache.block_size
        return 0


# ---------------------------------------------------------
# KV-CACHE OFFLOAD (CPU/NVMe)
# ---------------------------------------------------------
class OffloadedKVCache:
    """
    KV-Cache Offload to CPU/NVMe
    Para modelos que não cabem na GPU
    """

    def __init__(
        self,
        gpu_blocks: int,
        cpu_blocks: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = device

        self.gpu_cache = PagedKVCache(
            num_layers, num_heads, head_dim,
            block_size=block_size, num_blocks=gpu_blocks,
            dtype=dtype, device=device
        )
        self.cpu_cache = PagedKVCache(
            num_layers, num_heads, head_dim,
            block_size=block_size, num_blocks=cpu_blocks,
            dtype=dtype, device="cpu"
        )

        # LRU eviction policy
        self.access_order: List[int] = []

    def get_kv(
        self, seq_id: int, layer_idx: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Get KV, promove para GPU se estiver na CPU"""
        if seq_id in self.gpu_cache.allocated:
            self.access_order.remove(seq_id)
            self.access_order.append(seq_id)
            return self.gpu_cache.get_kv(seq_id, layer_idx)
        elif seq_id in self.cpu_cache.allocated:
            self._promote_to_gpu(seq_id)
            return self.gpu_cache.get_kv(seq_id, layer_idx)
        return None

    def _promote_to_gpu(self, seq_id: int):
        """Move sequência da CPU para a GPU (evict LRU se necessário)"""
        if len(self.gpu_cache.free_blocks) == 0:
            # Evict LRU
            lru_seq = self.access_order.pop(0)
            self._evict_to_cpu(lru_seq)

        # Move blocks
        cpu_blocks = self.cpu_cache.allocated.pop(seq_id)
        gpu_blocks = self.gpu_cache.allocate(
            seq_id, len(cpu_blocks) * self.block_size
        )

        # Copy data por layer
        for layer_idx in range(self.num_layers):
            cpu_k, cpu_v = self.cpu_cache.blocks[layer_idx]
            gpu_k, gpu_v = self.gpu_cache.blocks[layer_idx]

            for i, (cb, gb) in enumerate(zip(cpu_blocks, gpu_blocks)):
                gpu_k[gb].copy_(cpu_k[cb])
                gpu_v[gb].copy_(cpu_v[cb])

        self.access_order.append(seq_id)

    def _evict_to_cpu(self, seq_id: int):
        """Move sequência da GPU para a CPU"""
        if seq_id not in self.gpu_cache.allocated:
            return
        gpu_blocks = self.gpu_cache.allocated.pop(seq_id)
        cpu_blocks = self.cpu_cache.allocate(seq_id, len(gpu_blocks) * self.block_size)

        for layer_idx in range(self.num_layers):
            gpu_k, gpu_v = self.gpu_cache.blocks[layer_idx]
            cpu_k, cpu_v = self.cpu_cache.blocks[layer_idx]

            for i, (gb, cb) in enumerate(zip(gpu_blocks, cpu_blocks)):
                cpu_k[cb].copy_(gpu_k[gb])
                cpu_v[cb].copy_(gpu_v[gb])

        if seq_id in self.access_order:
            self.access_order.remove(seq_id)
