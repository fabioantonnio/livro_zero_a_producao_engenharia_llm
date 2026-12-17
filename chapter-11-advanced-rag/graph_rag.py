"""
GraphRAG: Knowledge Graph + Community Summaries
"""

import networkx as nx
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass, field
import community_louvain  # python-louvain
import json

@dataclass
class Entity:
    name: str
    type: str
    description: str
    source_chunks: List[str] = field(default_factory=list)

@dataclass
class Relationship:
    source: str
    target: str
    relation: str
    strength: float = 1.0
    source_chunks: List[str] = field(default_factory=list)

class GraphRAGIndexer:
    def __init__(self, llm_generate: Callable, embedder):
        self.llm = llm_generate
        self.embedder = embedder
        self.graph = nx.Graph()
        self.entities: Dict[str, Entity] = {}
        self.chunk_to_entities: Dict[str, List[str]] = {}
        self.communities: Dict[int, Dict] = {}
    
    def build_from_documents(self, documents: List[Dict]):
        """Pipeline completo: chunks → entities/relations → graph → communities → summaries"""
        
        # 1. Extrair entidades e relações de cada chunk
        print("Extracting entities and relations...")
        for doc in documents:
            chunk_id = doc['id']
            entities, relations = self._extract_entities_relations(doc['content'], chunk_id)
            
            for e in entities:
                if e.name not in self.entities:
                    self.entities[e.name] = e
                    self.graph.add_node(e.name, **e.__dict__)
                else:
                    self.entities[e.name].source_chunks.extend(e.source_chunks)
            
            for r in relations:
                self.graph.add_edge(r.source, r.target, 
                                  relation=r.relation, strength=r.strength,
                                  source_chunks=r.source_chunks)
            
            self.chunk_to_entities[chunk_id] = [e.name for e in entities]
        
        print(f"Graph built: {self.graph.number_of_nodes()} entities, {self.graph.number_of_edges()} relations")
        
        # 2. Detectar comunidades (Louvain)
        print("Detecting communities...")
        partition = community_louvain.best_partition(self.graph, resolution=1.0)
        
        comms = {}
        for node, comm_id in partition.items():
            comms.setdefault(comm_id, []).append(node)
        
        # 3. Gerar resumos por comunidade
        print("Generating community summaries...")
        for comm_id, nodes in comms.items():
            summary = self._summarize_community(nodes)
            self.communities[comm_id] = {
                'nodes': nodes,
                'summary': summary,
                'size': len(nodes),
                'subgraph': self.graph.subgraph(nodes),
            }
        
        print(f"GraphRAG index built: {len(self.communities)} communities")
    
    def _extract_entities_relations(self, text: str, source_id: str) -> Tuple[List[Entity], List[Relationship]]:
        """LLM extrai entidades e relações do texto"""
        prompt = f"""Extract entities and relationships from this text.
Format each line as:
ENTITY: name|type|description
RELATION: source_entity|target_entity|relation_type|strength(0-1)

Text: {text[:3000]}"""
        
        response = self.llm(prompt, temperature=0, max_tokens=1500)
        return self._parse_extraction(response, source_id)
    
    def _parse_extraction(self, response: str, source_id: str) -> Tuple[List[Entity], List[Relationship]]:
        entities = []
        relations = []
        
        for line in response.strip().split('\n'):
            line = line.strip()
            if line.startswith('ENTITY:'):
                parts = line[7:].split('|')
                if len(parts) >= 3:
                    entities.append(Entity(
                        name=parts[0].strip(),
                        type=parts[1].strip(),
                        description=parts[2].strip(),
                        source_chunks=[source_id]
                    ))
            elif line.startswith('RELATION:'):
                parts = line[9:].split('|')
                if len(parts) >= 4:
                    relations.append(Relationship(
                        source=parts[0].strip(),
                        target=parts[1].strip(),
                        relation=parts[2].strip(),
                        strength=float(parts[3].strip()) if parts[3].strip().replace('.','').isdigit() else 1.0,
                        source_chunks=[source_id]
                    ))
        return entities, relations
    
    def _summarize_community(self, nodes: List[str]) -> str:
        """Gera resumo da comunidade"""
        subgraph = self.graph.subgraph(nodes)
        
        entity_descs = [self.entities[n].description for n in nodes if n in self.entities]
        edge_descs = [f"{u} --{d['relation']}--> {v}" 
                     for u, v, d in subgraph.edges(data=True)]
        
        prompt = f"""Summarize this community of entities and relationships:
Entities: {entity_descs[:20]}
Relationships: {edge_descs[:30]}

Provide a concise summary capturing key themes, important entities, and their relationships:"""
        
        return self.llm(prompt, temperature=0.3, max_tokens=500)


class GraphRAGQuery:
    def __init__(self, indexer: GraphRAGIndexer, embedder, vector_store):
        self.indexer = indexer
        self.embedder = embedder
        self.vector_store = vector_store
    
    def global_search(self, query: str, top_k: int = 5) -> Dict:
        """Busca global: query vs community summaries"""
        q_emb = self.embedder.encode([query])[0]
        
        comm_summaries = {k: v['summary'] for k, v in self.indexer.communities.items()}
        
        return {'communities': [], 'answer': ''}
    
    def local_search(self, query: str, top_k: int = 10) -> Dict:
        """Busca local: entidades + vizinhos"""
        return {'entities': [], 'answer': ''}
    
    def drill_down(self, entity_name: str) -> Dict:
        """Drill-down: detalhes de uma entidade específica"""
        if entity_name not in self.indexer.entities:
            return {}
        
        entity = self.indexer.entities[entity_name]
        neighbors = list(self.indexer.graph.neighbors(entity_name))
        edges = [(entity_name, n, self.indexer.graph[entity_name][n]['relation']) for n in neighbors]
        
        return {
            'entity': entity.__dict__,
            'neighbors': neighbors,
            'relations': edges,
            'source_chunks': entity.source_chunks,
        }
