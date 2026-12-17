"""
HyDE: Gera documento hipotético → embed → busca
"""

def hyde_search(query: str, llm_generate: Callable, embedder, vector_store, 
                num_hypotheses: int = 5, top_k: int = 10) -> List[Dict]:
    """
    1. LLM gera documentos hipotéticos que responderiam à query
    2. Embed dos hipotéticos
    3. Busca com média dos embeddings
    """
    hypotheses = []
    
    for _ in range(num_hypotheses):
        prompt = f"""Write a document that would perfectly answer this question:
        
Question: {query}

Document:"""
        hypo = llm_generate(prompt, temperature=0.7, max_tokens=300)
        hypotheses.append(hypo)
    
    # Embed hypotheses
    hypo_embeddings = embedder.encode(hypotheses, show_progress=False)
    
    # Average embedding
    avg_embedding = hypo_embeddings.mean(axis=0)
    
    # Search
    results = vector_store.search(avg_embedding[None, :], k=top_k)[0]
    
    return results
