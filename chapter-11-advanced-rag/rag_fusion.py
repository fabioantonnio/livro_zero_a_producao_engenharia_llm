"""
RAG-Fusion: Múltiplas queries → Reciprocal Rank Fusion
"""

def rag_fusion(query: str, llm_generate: Callable, embedder, vector_store,
               num_queries: int = 4, top_k: int = 10, k: int = 60) -> List[Dict]:
    """
    1. Gera múltiplas queries relacionadas
    2. Busca para cada uma
    3. RRF: score = sum(1 / (rank + k))
    """
    # Gerar queries
    prompt = f"""Generate {num_queries} diverse search queries for this question:
    
Question: {query}

Queries (one per line):"""
    generated = llm_generate(prompt, temperature=0.7).strip().split('\n')
    queries = [query] + [q.strip() for q in generated if q.strip()][:num_queries-1]
    
    # Buscar para cada query
    all_results = {}
    for q in queries:
        q_emb = embedder.encode([q])[0]
        results = vector_store.search(q_emb[None, :], k=top_k)[0]
        for rank, doc in enumerate(results):
            doc_id = doc['id']
            if doc_id not in all_results:
                all_results[doc_id] = {'doc': doc, 'scores': []}
            all_results[doc_id]['scores'].append(1.0 / (rank + 1 + k))
    
    # RRF score
    for doc_id, data in all_results.items():
        data['rrf_score'] = sum(data['scores'])
    
    # Ordenar por RRF
    sorted_results = sorted(all_results.values(), key=lambda x: x['rrf_score'], reverse=True)
    
    return [d['doc'] for d in sorted_results[:top_k]]
