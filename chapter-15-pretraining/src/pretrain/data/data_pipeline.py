"""
Pipeline de dados de pré-treinamento (versão simplificada para aprendizado)
"""

import json
import hashlib
import re
from dataclasses import dataclass
from typing import Iterator, List, Dict, Optional
from pathlib import Path
import numpy as np


# ---------------------------------------------------------
# 1. EXTRAÇÃO E LIMPEZA BÁSICA DE HTML
# ---------------------------------------------------------
def clean_html(html: str) -> str:
    """Remove HTML tags, scripts, styles (versão simplificada sem BeautifulSoup)"""
    # Remove scripts e styles
    html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<noscript[^>]*>.*?</noscript>', '', html, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove todas as tags HTML restantes
    text = re.sub(r'<[^>]+>', ' ', html)
    
    # Decodifica entidades HTML básicas
    html_entities = {
        '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&nbsp;': ' ',
        '&aacute;': 'á', '&eacute;': 'é', '&iacute;': 'í', '&oacute;': 'ó', '&uacute;': 'ú',
        '&Aacute;': 'Á', '&Eacute;': 'É', '&Iacute;': 'Í', '&Oacute;': 'Ó', '&Uacute;': 'Ú',
        '&ccedil;': 'ç', '&Ccedil;': 'Ç', '&tilde;': '~',
    }
    for entity, char in html_entities.items():
        text = text.replace(entity, char)
    
    # Normaliza espaços em branco
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------------------------------------------------
# 2. QUALITY FILTERING (sem dependências externas pesadas)
# ---------------------------------------------------------
class QualityFilter:
    def __init__(
        self,
        min_length: int = 100,
        max_length: int = 100000,
        max_repetition_ratio: float = 0.3,
        target_langs: Optional[set] = None,
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.max_repetition_ratio = max_repetition_ratio
        self.target_langs = target_langs or {'en', 'pt', 'es', 'fr', 'de'}
    
    def filter(self, text: str) -> bool:
        """Retorna True se o texto passa no filtro de qualidade"""
        
        # 1. Comprimento
        if len(text) < self.min_length or len(text) > self.max_length:
            return False
        
        # 2. Não vazio
        if not text.strip():
            return False
        
        # 3. Não é gibberish (poucos caracteres alfanuméricos)
        if self._is_gibberish(text):
            return False
        
        # 4. Não é lista/catálogo (muitas linhas curtas)
        if self._is_list_or_catalog(text):
            return False
        
        # 5. Não tem repetição excessiva de n-gramas
        if self._has_excessive_repetition(text):
            return False
        
        return True
    
    def _is_gibberish(self, text: str) -> bool:
        """Verifica se o texto tem poucos caracteres alfanuméricos"""
        if len(text) == 0:
            return True
        alnum_ratio = sum(c.isalnum() for c in text) / len(text)
        return alnum_ratio < 0.5
    
    def _is_list_or_catalog(self, text: str) -> bool:
        """Verifica se o texto é principalmente uma lista de itens curtos"""
        lines = text.split('\n')
        if len(lines) == 0:
            return False
        short_lines = sum(1 for l in lines if len(l.strip()) < 20 and len(l.strip()) > 0)
        return short_lines / len(lines) > 0.5
    
    def _has_excessive_repetition(self, text: str, ngram: int = 3) -> bool:
        """Verifica repetição excessiva de n-gramas (trigramas por padrão)"""
        words = text.split()
        if len(words) < ngram + 1:
            return False
        ngrams = [' '.join(words[i:i+ngram]) for i in range(len(words) - ngram + 1)]
        if len(ngrams) == 0:
            return False
        unique_ratio = len(set(ngrams)) / len(ngrams)
        return unique_ratio < self.max_repetition_ratio


# ---------------------------------------------------------
# 3. PII REMOVAL (Remoção de Dados Pessoais)
# ---------------------------------------------------------
class PIIRemover:
    def __init__(self):
        self.patterns = {
            'EMAIL': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            'PHONE': re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'),
            'SSN': re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
            'CREDIT_CARD': re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'),
            'IP_ADDRESS': re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'),
            'API_KEY': re.compile(r'(api[_-]?key|apikey)[\s"\'=]*([\w-]{20,})', re.IGNORECASE),
        }
    
    def remove(self, text: str) -> str:
        """Substitui padrões PII por [REDACTED_TIPO]"""
        for name, pattern in self.patterns.items():
            text = pattern.sub(f'[REDACTED_{name}]', text)
        return text


# ---------------------------------------------------------
# 5. TOKENIZAÇÃO BPE SIMPLIFICADA
# ---------------------------------------------------------
class SimpleBPETokenizer:
    """Tokenizer BPE simplificado para fins educacionais"""
    
    def __init__(self, vocab_size: int = 50000):
        self.vocab_size = vocab_size
        self.vocab: Dict[str, int] = {}
        self.merges: List[tuple] = []
        self.special_tokens: Dict[str, int] = {}
    
    def train(self, texts: List[str], special_tokens: List[str] = None):
        """Treina o tokenizer BPE em uma lista de textos"""
        special_tokens = special_tokens or ["<|endoftext|>", "<|pad|>", "<|mask|>"]
        
        # Adicionar tokens especiais
        for i, token in enumerate(special_tokens):
            self.special_tokens[token] = i
            self.vocab[token] = i
        
        # Contar palavras iniciais (caracteres individuais)
        word_counts: Dict[str, int] = {}
        for text in texts:
            for word in text.split():
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Dividir palavras em caracteres
        vocab = {}
        for word, count in word_counts.items():
            chars = tuple(word)
            vocab[chars] = vocab.get(chars, 0) + count
        
        # Iterativamente mesclar pares mais frequentes
        current_vocab = dict(vocab)
        while len(self.vocab) < self.vocab_size and len(current_vocab) > 0:
            # Contar pares adjacentes
            pair_counts: Dict[tuple, int] = {}
            for chars, count in current_vocab.items():
                for i in range(len(chars) - 1):
                    pair = (chars[i], chars[i+1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + count
            
            if not pair_counts:
                break
            
            # Encontrar par mais frequente
            best_pair = max(pair_counts, key=pair_counts.get)
            
            # Mesclar par em todo vocabulário
            new_vocab = {}
            merged = best_pair[0] + best_pair[1]
            for chars, count in current_vocab.items():
                new_chars = []
                i = 0
                while i < len(chars):
                    if i < len(chars) - 1 and chars[i] == best_pair[0] and chars[i+1] == best_pair[1]:
                        new_chars.append(merged)
                        i += 2
                    else:
                        new_chars.append(chars[i])
                        i += 1
                new_vocab[tuple(new_chars)] = count
            
            current_vocab = new_vocab
            self.merges.append(best_pair)
            
            # Adicionar merged ao vocabulário
            if merged not in self.vocab:
                self.vocab[merged] = len(self.vocab)
    
    def encode(self, text: str) -> List[int]:
        """Codifica texto em lista de IDs de tokens"""
        # Simplificado: dividir por caracteres e aplicar merges
        tokens = []
        for char in text:
            if char in self.vocab:
                tokens.append(self.vocab[char])
            else:
                tokens.append(self.vocab.get('<|pad|>', 0))
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decodifica lista de IDs em texto"""
        id_to_token = {v: k for k, v in self.vocab.items()}
        return ''.join(id_to_token.get(tid, '') for tid in token_ids)


# ---------------------------------------------------------
# 6. DATALOADER DE PRÉ-TREINO (Sequências Empacotadas)
# ---------------------------------------------------------
class PretrainingDataLoader:
    def __init__(
        self,
        token_ids: List[int],
        seq_len: int = 512,
        batch_size: int = 4,
        seed: int = 42,
    ):
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        
        # Calcular número de sequências completas
        self.num_sequences = len(token_ids) // seq_len
        
    def __iter__(self):
        """Gera batches de (input_ids, labels)"""
        import random
        rng = random.Random(self.seed)
        
        # Índices de sequência embaralhados
        seq_indices = list(range(self.num_sequences))
        rng.shuffle(seq_indices)
        
        for i in range(0, len(seq_indices), self.batch_size):
            batch_indices = seq_indices[i:i + self.batch_size]
            
            input_batch = []
            label_batch = []
            
            for seq_idx in batch_indices:
                start = seq_idx * self.seq_len
                end = start + self.seq_len
                
                sequence = self.token_ids[start:end]
                input_batch.append(sequence[:-1])  # Todos exceto o último
                label_batch.append(sequence[1:])   # Todos exceto o primeiro
            
            yield {
                'input_ids': input_batch,
                'labels': label_batch,
            }


# ---------------------------------------------------------
# 7. PIPELINE COMPLETO (Orquestração)
# ---------------------------------------------------------
def run_data_pipeline(
    input_files: List[str],
    output_dir: str,
    vocab_size: int = 50000,
    seq_len: int = 512,
    batch_size: int = 4,
):
    """Executa pipeline completo de dados"""
    from pathlib import Path
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Coletar todos os textos
    all_texts = []
    for input_file in input_files:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                text = record.get('text', '')
                all_texts.append(text)
    
    print(f"Coletados {len(all_texts)} documentos")
    
    # 1. Limpar HTML
    cleaned = [clean_html(t) for t in all_texts]
    
    # 2. Quality Filter
    qf = QualityFilter()
    filtered = [t for t in cleaned if qf.filter(t)]
    print(f"Após quality filter: {len(filtered)} documentos")
    
    # 3. PII Removal
    pii = PIIRemover()
    pii_removed = [pii.remove(t) for t in filtered]
    
    # 4. Deduplicação
    deduper = MinHashDeduper()
    deduped = []
    for i, text in enumerate(pii_removed):
        if not deduper.add(f"doc_{i}", text):
            deduped.append(text)
    print(f"Após dedup: {len(deduped)} documentos")
    
    # 5. Treinar tokenizer
    tokenizer = SimpleBPETokenizer(vocab_size=vocab_size)
    tokenizer.train(deduped[:10000])  # Usar amostra para treinar
    
    # 6. Tokenizar todos os documentos
    all_token_ids = []
    for text in deduped:
        token_ids = tokenizer.encode(text)
        all_token_ids.extend(token_ids)
        all_token_ids.append(tokenizer.vocab.get('<|endoftext|>', 0))
    
    print(f"Total de tokens: {len(all_token_ids):,}")
    
    # 7. Criar dataloader
    dataloader = PretrainingDataLoader(
        token_ids=all_token_ids,
        seq_len=seq_len,
        batch_size=batch_size,
    )
    
    return tokenizer, dataloader
