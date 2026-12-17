"""
Self-Query: LLM gera filtros de metadata para busca estruturada
"""

import json

def self_query_retrieval(query: str, llm_generate: Callable, 
                         vector_store, embedder, 
                         metadata_schema: Dict) -> List[Dict]:
    """
    metadata_schema: {'field_name': {'type': 'string|number|date', 'description': '...'}}
    """
    schema_str = json.dumps(metadata_schema, indent=2)
    
    prompt = f"""Extract search filters from this query.

Query: {query}

Available metadata fields:
{schema_str}

Output JSON:
{{
    "query": "semantic search query",
    "filters": {{"field": "value", "field2": {{"$gte": 2023}}}},
    "reasoning": "why these filters"
}}"""
    
    response = llm_generate(prompt, temperature=0.2)
    try:
        parsed = json.loads(response)
        semantic_query = parsed['query']
        filters = parsed.get('filters', {})
    except:
        semantic_query = query
        filters = {}
    
    # Buscar com filtros (se o vector_store suportar; caso contrario, ignora filtro)
    q_emb = embedder.encode([semantic_query])[0]
    try:
        results = vector_store.search(q_emb[None, :], k=10, filter=filters)[0]
    except TypeError:
        # VectorStore nao suporta parametro 'filter' - buscar sem filtro
        results = vector_store.search(q_emb[None, :], k=10)[0]
    
    return results
