"""
Estratégias de chunking para RAG
"""

from typing import List
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter


class Chunker:
    @staticmethod
    def fixed_size(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """Chunking fixo por caracteres"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)
    
    @staticmethod
    def semantic(text: str, embedder, threshold: float = 0.7,
                 min_chunk_size: int = 100, max_chunk_size: int = 1000) -> List[str]:
        """
        Semantic Chunking: agrupa sentenças semanticamente similares
        Baseado em: "Semantic Chunking for RAG" (2024)
        """
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= 1:
            return [text]
        
        # Embed sentenças
        sent_embeddings = embedder.encode(sentences, show_progress=False)
        
        chunks = []
        current_chunk = [sentences[0]]
        current_emb = sent_embeddings[0]
        
        for i in range(1, len(sentences)):
            sim = float(np.dot(current_emb, sent_embeddings[i]))
            
            # Verificar tamanho
            current_text = ' '.join(current_chunk)
            if len(current_text) > max_chunk_size or (sim < threshold and len(current_text) > min_chunk_size):
                chunks.append(current_text)
                current_chunk = [sentences[i]]
                current_emb = sent_embeddings[i]
            else:
                current_chunk.append(sentences[i])
                # Média móvel do embedding (len já foi incrementado pelo append acima,
                # então usamos len-1 como contador de sentenças anteriores)
                current_emb = (current_emb * (len(current_chunk) - 1) + sent_embeddings[i]) / len(current_chunk)
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    @staticmethod
    def recursive_structure(text: str, max_chunk_size: int = 1000) -> List[str]:
        """Chunking respeitando estrutura: headers, code blocks, tables"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=100,
            separators=[
                "\n## ", "\n### ", "\n#### ",  # Headers
                "\n```",                      # Code blocks
                "\n|",                        # Tables
                "\n\n", "\n", ". ", " ", ""
            ],
        )
        return splitter.split_text(text)


from dataclasses import dataclass
from typing import Optional


@dataclass
class DocumentChunk:
    content: str
    metadata: Dict
    embedding: Optional[np.ndarray] = None
    chunk_id: Optional[str] = None


class DocumentProcessor:
    def __init__(self, embedder, chunker: str = 'recursive', **chunk_kwargs):
        self.embedder = embedder
        self.chunker = chunker
        self.chunk_kwargs = chunk_kwargs
    
    def process(self, documents: List[Dict]) -> List[DocumentChunk]:
        """
        documents: [{'content': str, 'metadata': {source, title, ...}}]
        """
        all_chunks = []
        
        for doc in documents:
            content = doc['content']
            base_meta = doc.get('metadata', {})
            
            # Chunking
            if self.chunker == 'fixed':
                chunks = Chunker.fixed_size(content, **self.chunk_kwargs)
            elif self.chunker == 'semantic':
                chunks = Chunker.semantic(content, self.embedder, **self.chunk_kwargs)
            elif self.chunker == 'recursive':
                chunks = Chunker.recursive_structure(content, **self.chunk_kwargs)
            else:
                raise ValueError(f"Chunking desconhecido: {self.chunker}")
            
            # Embeddings
            texts = [c for c in chunks if c.strip()]
            if not texts:
                continue
            
            embeddings = self.embedder.encode_passages(texts, show_progress=False)
            
            for i, (text, emb) in enumerate(zip(texts, embeddings)):
                chunk = DocumentChunk(
                    content=text,
                    metadata={**base_meta, 'chunk_index': i, 'chunk_count': len(texts)},
                    embedding=emb,
                    chunk_id=f"{base_meta.get('doc_id', 'doc')}_{i}",
                )
                all_chunks.append(chunk)
        
        return all_chunks