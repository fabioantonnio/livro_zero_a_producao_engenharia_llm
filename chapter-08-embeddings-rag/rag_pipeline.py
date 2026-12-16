"""
RAG Pipeline Production-Ready: Indexing + Query + Evaluation
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    # Embedding
    embed_model: str = 'intfloat/e5-base-v2'
    embed_batch_size: int = 64
    
    # Chunking
    chunker: str = 'recursive'
    chunk_size: int = 512
    chunk_overlap: int = 50
    
    # Vector Store
    index_type: str = 'hnsw'
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    
    # Retrieval
    top_k_retrieve: int = 50
    top_k_rerank: int = 10
    use_reranker: bool = True
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    
    # Generation
    max_context_tokens: int = 3000
    temperature: float = 0.1
    max_answer_tokens: int = 512


class RAGPipeline:
    def __init__(self, config: RAGConfig):
        self.config = config
        
        from embedding_models import EmbeddingModel
        from vector_store import VectorStore
        from reranking import Reranker, HybridReranker
        from generation import RAGGenerator, GroundingVerifier
        from chunking import DocumentProcessor, Chunker
        
        self.embedder = EmbeddingModel(config.embed_model, batch_size=config.embed_batch_size)
        self.vector_store = VectorStore(
            dim=self.embedder.dim,
            index_type=config.index_type,
            hnsw_m=config.hnsw_m,
            hnsw_ef_construction=config.hnsw_ef_construction,
            hnsw_ef_search=config.hnsw_ef_search,
        )
        self.processor = DocumentProcessor(self.embedder, config.chunker,
                                          chunk_size=config.chunk_size,
                                          chunk_overlap=config.chunk_overlap)
        
        if config.use_reranker:
            self.reranker = Reranker(config.reranker_model)
            self.hybrid_reranker = HybridReranker({'retrieval': 0.3, 'cross_encoder': 0.7})
        
        self.llm_client = None
        self.generator = RAGGenerator(self.llm_client, config.max_context_tokens)
        self.verifier = GroundingVerifier(self.llm_client)
        self.indexed = False
    
    def set_llm_client(self, llm_client):
        """Define o cliente LLM para geração e verificação"""
        self.llm_client = llm_client
        self.generator.llm = llm_client
        self.verifier.llm = llm_client
        self.indexed = False
    
    def index(self, documents: List[Dict], save_path: str = None):
        """Indexa documentos: chunk → embed → add to vector store"""
        logger.info(f"Processando {len(documents)} documentos...")
        chunks = self.processor.process(documents)
        logger.info(f"Criados {len(chunks)} chunks")
        
        import numpy as np
        vectors = np.stack([c.embedding for c in chunks])
        ids = [c.chunk_id for c in chunks]
        metadata = [c.metadata for c in chunks]
        
        logger.info("Adicionando ao vector store...")
        self.vector_store.add(vectors, ids, metadata)
        self.indexed = True
        
        if save_path:
            self.vector_store.save(save_path)
            logger.info(f"Índice salvo em {save_path}")
    
    def load_index(self, path: str):
        self.vector_store = VectorStore.load(path)
        self.indexed = True
    
    def query(self, question: str, return_context: bool = False,
              verify_grounding: bool = False) -> Dict:
        if not self.indexed:
            raise RuntimeError("Índice não carregado. Execute index() ou load_index() primeiro.")
        
        # 1. Embed query
        q_emb = self.embedder.encode_queries([question])[0]
        
        # 2. Retrieval
        logger.debug(f"Retrieving top-{self.config.top_k_retrieve}...")
        retrieved = self.vector_store.search(q_emb[None, :], k=self.config.top_k_retrieve)[0]
        
        # 3. Reranking
        if self.config.use_reranker:
            logger.debug(f"Reranking top-{self.config.top_k_rerank}...")
            retrieved = self.reranker.rerank(question, retrieved, self.config.top_k_rerank)
            retrieved = self.hybrid_reranker.rerank(question, retrieved)
        
        # 4. Selecionar top-k final para contexto
        contexts = retrieved[:self.config.top_k_rerank]
        
        # 5. Geração
        if self.generator.llm is not None:
            answer = self.generator.generate(question, contexts,
                                           self.config.temperature,
                                           self.config.max_answer_tokens)
            result = {
                'question': question,
                'contexts': contexts,
                'answer': answer['answer'],
                'citations': answer['citations'],
            }
        else:
            result = {
                'question': question,
                'contexts': contexts,
                'answer': None,
                'citations': None,
                'warning': 'LLM client not configured in generator'
            }
        
        # 6. Verificação de grounding (opcional)
        if verify_grounding and result.get('answer'):
            grounding = self.verifier.verify(result['answer'], contexts)
            result['grounding'] = grounding
        
        return result
    
    def evaluate(self, test_queries: List[Dict], k_values: List[int] = [1, 5, 10, 50]) -> Dict:
        """Avalia métricas de retrieval: Hit Rate, MRR, Recall"""
        all_retrieved = []
        for q in test_queries:
            q_emb = self.embedder.encode_queries([q['query']])[0]
            retrieved = self.vector_store.search(q_emb[None, :], k=max(k_values))[0]
            retrieved_ids = [r['id'] for r in retrieved]
            all_retrieved.append(retrieved_ids)
        
        return self._compute_retrieval_metrics(
            [q['relevant_ids'] for q in test_queries],
            all_retrieved,
            k_values
        )
    
    def _compute_retrieval_metrics(self, relevant_ids_list, retrieved_ids_list, k_values):
        metrics = {k: {'hit_rate': 0.0, 'mrr': 0.0, 'recall': 0.0} for k in k_values}
        total_queries = len(relevant_ids_list)
        
        for relevant_ids, retrieved_ids in zip(relevant_ids_list, retrieved_ids_list):
            relevant_set = set(relevant_ids)
            for k in k_values:
                top_k = retrieved_ids[:k]
                # Hit Rate
                if any(r in relevant_set for r in top_k):
                    metrics[k]['hit_rate'] += 1
                # MRR
                for rank, rid in enumerate(top_k, 1):
                    if rid in relevant_set:
                        metrics[k]['mrr'] += 1.0 / rank
                        break
                # Recall
                hits = sum(1 for r in top_k if r in relevant_set)
                if len(relevant_set) > 0:
                    metrics[k]['recall'] += hits / len(relevant_set)
        
        for k in k_values:
            metrics[k]['hit_rate'] /= total_queries
            metrics[k]['mrr'] /= total_queries
            metrics[k]['recall'] /= total_queries
        
        return metrics