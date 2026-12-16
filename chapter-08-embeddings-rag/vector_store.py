"""
FAISS Index Factory: HNSW, IVF+PQ, IVF+HNSW, GPU
"""

import faiss
import numpy as np
from typing import Literal


def create_faiss_index(
    dim: int,
    index_type: Literal['flat', 'hnsw', 'ivf_flat', 'ivf_pq', 'ivf_hnsw'] = 'hnsw',
    metric: Literal['ip', 'l2'] = 'ip',  # inner product (cosseno se normalizado) ou L2
    nlist: int = 1024,          # IVF: número de centroids
    nprobe: int = 32,           # IVF: clusters a buscar
    m: int = 16,                # PQ: subquantizadores
    bits: int = 8,              # PQ: bits por subquantizador
    hnsw_m: int = 32,           # HNSW: conexões por nó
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
        # HNSW como quantizer para IVF (melhor recall)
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
        
        # Treinar se necessário (IVF) - usar amostra aleatória para melhor representatividade
        if not self.is_trained and hasattr(self.index, 'train'):
            train_size = min(N, 100000)
            train_indices = np.random.choice(N, train_size, replace=False)
            print(f"Treinando índice com {train_size} vetores (amostra aleatória)...")
            self.index.train(vectors[train_indices])
            self.is_trained = True
        
        # Adicionar
        self.index.add_with_ids(vectors, internal_ids)
        
        # Mapear IDs
        for i, ext_id in enumerate(ids):
            self.id_map[self.next_id + i] = ext_id
            if metadata:
                self.metadata[ext_id] = metadata[i]
        
        self.next_id += N
        return ids
    
    def search(self, query_vectors: np.ndarray, k: int = 10, 
               filter_fn: callable = None) -> list:
        """
        query_vectors: (Q, dim) ou (dim,)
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
                if filter_fn and not filter_fn(meta):
                    continue
                q_results.append({
                    'id': ext_id,
                    'score': float(score),
                    'rank': len(q_results),  # rank contínuo sem gaps
                    'metadata': meta,
                })
            results.append(q_results)
        return results
    
    def delete(self, ids: list):
        """Remove IDs externos"""
        int_ids = [k for k, v in self.id_map.items() if v in ids]
        if int_ids:
            self.index.remove_ids(np.array(int_ids, dtype=np.int64))
            for ext_id in ids:
                self.id_map = {k: v for k, v in self.id_map.items() if v != ext_id}
                self.metadata.pop(ext_id, None)
    
    def save(self, path: str):
        """Salva índice + metadados (usa JSON para metadados - mais seguro que pickle)"""
        faiss.write_index(self.index, f"{path}.faiss")
        import json
        with open(f"{path}.meta.json", 'w') as f:
            json.dump({'id_map': self.id_map, 'metadata': self.metadata, 'next_id': self.next_id}, f)
    
    @classmethod
    def load(cls, path: str, **kwargs):
        index = faiss.read_index(f"{path}.faiss")
        import json
        with open(f"{path}.meta.json", 'r') as f:
            meta = json.load(f)
        # Criar instância sem criar novo índice (usa __new__ para evitar __init__)
        store = cls.__new__(cls)
        store.dim = index.d
        store.index = index
        store.id_map = {int(k): v for k, v in meta['id_map'].items()}  # JSON salva chaves como str; converte de volta para int
        store.metadata = meta['metadata']
        store.next_id = meta['next_id']
        store.is_trained = True
        return store


# ---------------------------------------------------------
# EXEMPLO DE USO
# ---------------------------------------------------------
if __name__ == '__main__':
    # Dados simulados
    N, dim = 100000, 768
    vectors = np.random.randn(N, dim).astype(np.float32)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # Normalizar para IP
    
    # Criar store
    store = VectorStore(dim, index_type='hnsw', hnsw_m=32, hnsw_ef_construction=200)
    
    # Adicionar em batches
    batch_size = 10000
    for i in range(0, N, batch_size):
        store.add(vectors[i:i+batch_size])
        print(f"Adicionados {min(i+batch_size, N)}/{N}")
    
    # Busca
    query = vectors[0:1]
    results = store.search(query, k=5)
    print(f"Top-5: {[(r['id'], r['score']) for r in results[0]]}")
    
    # Salvar
    store.save('my_vector_store')