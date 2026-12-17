"""
Self-RAG: LLM com tokens de reflexão para controle automático de RAG
"""

from typing import List, Dict, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# Tokens especiais Self-RAG
SELF_RAG_TOKENS = {
    'retrieve': '[RETRIEVE]',
    'is_rel': '[IS_REL]',
    'is_sup': '[IS_SUP]',
    'is_use': '[IS_USE]',
    'continue': '[CONTINUE]',
    'no_retrieve': '[NO_RETRIEVE]',
    'relevant': 'Relevant',
    'irrelevant': 'Irrelevant',
    'supported': 'Fully supported',
    'partially_supported': 'Partially supported',
    'unsupported': 'Not supported',
    'useful': 'Useful',
    'not_useful': 'Not useful',
}

class SelfRAGModel:
    """
    Wrapper para modelo Self-RAG (requer modelo treinado com reflection tokens)
    Ex: self-rag-7b, self-rag-llama2-7b
    """
    def __init__(self, model_name: str = "selfrag/selfrag_llama2_7b", device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_with_reflection(self, query: str, docs: List[str] = None) -> Dict:
        """
        Gera resposta com tokens de reflexão
        """
        if docs:
            doc_str = "\n".join([f"[Doc {i+1}] {d}" for i, d in enumerate(docs)])
            prompt = f"Query: {query}\nDocuments:\n{doc_str}\n\nResponse:"
        else:
            prompt = f"Query: {query}\n\nResponse:"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        return self._parse_self_rag_response(full_response, query)
    
    def _parse_self_rag_response(self, response: str, query: str) -> Dict:
        """Parseia tokens de reflexão e executa ações"""
        actions = []
        final_answer = ""
        retrieved_docs = []
        
        lines = response.split('\n')
        for line in lines:
            if SELF_RAG_TOKENS['retrieve'] in line:
                actions.append({'type': 'retrieve', 'query': query})
            elif SELF_RAG_TOKENS['is_rel'] in line:
                rel = 'Relevant' in line
                actions.append({'type': 'is_rel', 'relevant': rel})
            elif SELF_RAG_TOKENS['is_sup'] in line:
                if 'Fully supported' in line:
                    sup = 'fully'
                elif 'Partially supported' in line:
                    sup = 'partial'
                else:
                    sup = 'unsupported'
                actions.append({'type': 'is_sup', 'support': sup})
            elif SELF_RAG_TOKENS['is_use'] in line:
                use = 'Useful' in line
                actions.append({'type': 'is_use', 'useful': use})
            elif not any(t in line for t in SELF_RAG_TOKENS.values()):
                final_answer += line + "\n"
        
        return {
            'answer': final_answer.strip(),
            'reflection_actions': actions,
            'raw_response': response,
        }

# ---------------------------------------------------------
# SELF-RAG SEM MODELO ESPECIAL (Prompt-based)
# ---------------------------------------------------------
class SelfRAGPromptBased:
    """Self-RAG via prompting (para modelos nao fine-tunados)"""
    
    def __init__(self, llm_generate: Callable, vector_store, embedder):
        self.llm = llm_generate
        self.vector_store = vector_store
        self.embedder = embedder
    
    def run(self, query: str, max_docs: int = 5) -> Dict:
        need_retrieve = self._should_retrieve(query)
        
        docs = []
        if need_retrieve:
            q_emb = self.embedder.encode([query])[0]
            results = self.vector_store.search(q_emb[None, :], k=max_docs*2)[0]
            docs = results[:max_docs]
        
        relevant_docs = []
        for doc in docs:
            is_rel = self._is_relevant(query, doc['content'])
            if is_rel:
                relevant_docs.append(doc)
        
        if relevant_docs:
            answer = self._generate_with_citations(query, relevant_docs)
        else:
            answer = "I don't have enough information to answer this question."
        
        return {
            'answer': answer,
            'retrieved': len(docs),
            'relevant': len(relevant_docs),
            'sources': relevant_docs,
        }
    
    def _should_retrieve(self, query: str) -> bool:
        prompt = f"""Question: {query}

Should I retrieve external documents to answer this? 
Consider: factual query, recent events, specific data, unknown topic.
Answer only: [RETRIEVE] or [NO_RETRIEVE]"""
        resp = self.llm(prompt, temperature=0)
        return SELF_RAG_TOKENS['retrieve'] in resp
    
    def _is_relevant(self, query: str, doc: str) -> bool:
        prompt = f"""Query: {query}
Document: {doc[:1000]}

Is this document relevant to answering the query?
Answer only: [IS_REL] Relevant or [IS_REL] Irrelevant"""
        resp = self.llm(prompt, temperature=0)
        return 'Relevant' in resp
    
    def _generate_with_citations(self, query: str, docs: List[Dict]) -> str:
        context = "\n".join([f"[Source {i+1}] {d['content']}" for i, d in enumerate(docs)])
        
        prompt = f"""Answer the query using the provided sources. 
For each claim, evaluate support: [IS_SUP] Fully supported / Partially supported / Not supported
Then decide usage: [IS_USE] Useful / Not useful

Query: {query}
Context:
{context}

Answer with citations [Source X]:"""
        
        return self.llm(prompt, temperature=0.2)
