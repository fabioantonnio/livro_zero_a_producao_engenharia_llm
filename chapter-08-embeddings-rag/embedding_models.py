"""
Modelos de embedding recomendados (2024) com HuggingFace
"""

from sentence_transformers import SentenceTransformer
import torch


class EmbeddingModel:
    """
    Wrapper para modelos de embedding com cache, batching e suporte a instruções.
    """
    
    def __init__(self, model_name: str = 'intfloat/e5-base-v2', 
                 device: str = None, normalize: bool = True, 
                 batch_size: int = 32):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.normalize = normalize
        self.batch_size = batch_size
        self.model_name = model_name
        
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.max_seq = self.model.max_seq_length
        
        # Torch compile para aceleração (PyTorch 2.0+)
        try:
            self.model = torch.compile(self.model, mode='reduce-overhead')
        except Exception:
            pass
    
    def encode(self, texts: list, show_progress: bool = True, 
               convert_to_numpy: bool = True):
        """Encode com batching automático"""
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=not convert_to_numpy,
            normalize_embeddings=self.normalize,
            device=self.device,
        )
        return embeddings
    
    def encode_queries(self, queries: list, **kwargs) -> torch.Tensor:
        """Para modelos E5: adicionar prefixo 'query: '"""
        if 'e5' in self.model_name.lower():
            queries = [f"query: {q}" for q in queries]
        return self.encode(queries, **kwargs)
    
    def encode_passages(self, passages: list, **kwargs) -> torch.Tensor:
        """Para modelos E5/BGE: adicionar prefixo 'passage: '"""
        if any(x in self.model_name.lower() for x in ['e5', 'bge']):
            passages = [f"passage: {p}" for p in passages]
        return self.encode(passages, **kwargs)


# Exemplo de uso
if __name__ == '__main__':
    embedder = EmbeddingModel('intfloat/e5-base-v2', batch_size=64)
    
    queries = ["What is attention mechanism?", "How does RAG work?"]
    passages = [
        "Attention mechanism allows models to focus on relevant parts of input...",
        "RAG combines retrieval with generation for grounded answers...",
    ]
    
    q_emb = embedder.encode_queries(queries)
    p_emb = embedder.encode_passages(passages)
    
    # Similaridade cosseno (já normalizados)
    similarities = q_emb @ p_emb.T  # (2, 2)
    print(similarities)