# Limpeza, tokenização, vocabulary
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer

def limpar_texto(texto):
    """Limpa texto removendo caracteres especiais, pontuação e normalizando."""
    if not isinstance(texto, str):
        return ""
    
    # Converter para minúsculas
    texto = texto.lower()
    
    # Remover pontuação
    texto = texto.translate(str.maketrans("", "", string.punctuation))
    
    # Remover números
    texto = re.sub(r'\d+', '', texto)
    
    # Remover espaços extras
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    return texto

def criar_vectorizer_tfidf(max_features=5000):
    """Cria um vetorizador TF-IDF."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=None,  # Não remover stop words para português
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    return vectorizer

if __name__ == "__main__":
    # Exemplo de uso
    textos = [
        "Como faço para bloquear meu cartão?",
        "Qual é o meu saldo atual?",
        "Quero abrir uma conta corrente"
    ]
    textos_limpos = [limpar_texto(t) for t in textos]
    print("Textos limpos:", textos_limpos)
