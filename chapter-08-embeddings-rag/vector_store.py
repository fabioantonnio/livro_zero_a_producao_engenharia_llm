"""
FAISS Index Factory: HNSW, IVF+PQ, IVF+HNSW, GPU
"""

import faiss
import numpy as np
from typing import Literal


def create_faiss_index(
    dim: int,
    index_type: Literal['flat', 'hnsw', 'ivf_flat', 'ivf_pq', 'ivf_hnsw'] = 'hnsw',
    metric: Literal['ip', 'l2'] = 'ip',
    nlist: int = 1024,
    nprobe: int = 32,
    m: int = 16,
    bits: int = 8,
    hnsw_m: int = 32,
    hnsw_ef_construction: int = 200,
    hnsw_ef_search: int = 128,
    use_gpu: bool = False,
) -> faiss.Index:
    """
    Cria índice FAISS otimizado para busca de similaridade.
    """
    faiss_metric = faiss.METRIC_INNER_PRODUCT if metric == 'ip' else faiss.METRIC_L2
    
    if index_type == 'flat':
        index = faiss.IndexFlatIP(dim) if metric == 'ip' else faiss.IndexFlatL2(dim)
    
    elif index_type == 'hnsw':
        index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss_metric)
        index.hnsw.efConstruction = hnsw_ef_construction
        index.hnsw.efSearch = hnsw_ef_search
    
    elif index_type == 'ivf_flat':
        quantizer = faiss.IndexFlatIP(dim) if metric == 'ip' else faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss_metric)
        index.nprobe = nprobe
    
    elif index_type == 'ivf_pq':
        quantizer = faiss.IndexFlatIP(dim) if metric == 'ip' else faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, bits, faiss_metric)
        index.nprobe = nprobe
    
    elif index_type == 'ivf_hnsw':
        hnsw_index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss_metric)
        hnsw_index.hnsw.efConstruction = hnsw_ef_construction
        index = faiss.IndexIVFFlat(hnsw_index, dim, nlist, faiss_metric)
        index.nprobe = nprobe
    
    else:
        raise ValueError(f"Tipo de índice desconhecido: {index_type}")
    
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    
    return index


class VectorStore:
    def __init__(self, dim: int, index_type: str = 'hnsw', **kwargs):
        self.dim = dim
        self.index = create_faiss_index(dim, index_type, **kwargs)
        self.id_map = {}   # internal_id -> external_id
        self.metadata = {}  # external_id -> dict
        self.next_id = 0
        self.is_trained = False
    
    def add(self, vectors: np.ndarray, ids: list = None, metadata: list = None):
        """
        Adiciona vetores ao índice.
        vectors: (N, dim) float32
        ids: lista de IDs externos (strings)
        metadata: lista de dicts
        """
        assert vectors.shape[1] == self.dim
        assert vectors.dtype == np.float32
        
        N = vectors.shape[0]
        if ids is None:
            ids = [str(self.next_id + i) for i in range(N)]
        
        internal_ids = np.arange(self.next_id, self.next_id + N, dtype=np.int64)
        
        # Treinar se necessário (IVF)
        if not self.is_trained and hasattr(self.index, 'train'):
            train_size = min(N, 100000)
            train_indices = np.random.choice(N, train_size, replace=False)
            self.index.train(vectors[train_indices])
            self.is_trained = True
        
        self.index.add_with_ids(vectors, internal_ids)
        
        for i, ext_id in enumerate(ids):
            self.id_map[self.next_id + i] = ext_id
            if metadata:
                self.metadata[ext_id] = metadata[i]
        
        self.next_id += N
        return ids
    
    def search(self, query_vectors: np.ndarray, k: int = 10):
        """
        Busca os k vizinhos mais próximos.
        Retorna: lista de [(external_id, score, metadata), ...] por query
        """
        if query_vectors.ndim == 1:
            query_vectors = query_vectors[None, :]
        
        scores, internal_ids = self.index.search(query_vectors.astype(np.float32), k)
        
        results = []
        for q_idx in range(query_vectors.shape[0]):
            q_results = []
            for int_id, score in zip(internal_ids[q_idx], scores[q_idx]):
                if int_id == -1:
                    continue
                ext_id = self.id_map.get(int_id)
                if ext_id is None:
                    continue
                meta = self.metadata.get(ext_id, {})
                q_results.append({
                    'id': ext_id,
                    'score': float(score),
                    'metadata': meta,
                })
            results.append(q_results)
        return results