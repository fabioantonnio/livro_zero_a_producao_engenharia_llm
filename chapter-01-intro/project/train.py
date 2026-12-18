# Loop único: python train.py --model tfidf
import argparse
import pandas as pd
import sys
import os

# Adicionar o diretório pai ao path para importar os módulos
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import download_and_save
from models.baseline_tfidf import treinar_baseline_tfidf
from models.baseline_mlp import gerar_embeddings, treinar_baseline_mlp
from models.baseline_llm import classificar_com_llm

def carregar_dados():
    """Carrega os dados de treino e validação."""
    train_df = pd.read_parquet("data/train.parquet")
    val_df = pd.read_parquet("data/val.parquet")
    
    X_train = train_df['text'].tolist()
    y_train = train_df['label'].tolist()
    X_val = val_df['text'].tolist()
    y_val = val_df['label'].tolist()
    
    return X_train, y_train, X_val, y_val

def main():
    parser = argparse.ArgumentParser(description='Treina modelo de classificação de intenção')
    parser.add_argument('--model', type=str, default='tfidf', 
                       choices=['tfidf', 'mlp', 'llm'],
                       help='Modelo a treinar (padrão: tfidf)')
    parser.add_argument('--download', action='store_true',
                       help='Baixar dados antes de treinar')
    
    args = parser.parse_args()
    
    if args.download:
        download_and_save()
    
    X_train, y_train, X_val, y_val = carregar_dados()
    
    if args.model == 'tfidf':
        treinar_baseline_tfidf(X_train, y_train, X_val, y_val)
    elif args.model == 'mlp':
        # Gerar embeddings antes de treinar o MLP (ele espera vetores numéricos, não textos brutos)
        X_train_emb = gerar_embeddings(X_train)
        X_val_emb   = gerar_embeddings(X_val)
        treinar_baseline_mlp(X_train_emb, y_train, X_val_emb, y_val)
    elif args.model == 'llm':
        # Para LLM, apenas exemplos few-shot
        exemplos = [
            {"texto": X_train[i], "intencao": y_train[i]} 
            for i in range(min(5, len(X_train)))
        ]
        classificar_com_llm(X_val[0], exemplos)
    
    print("✅ Treino concluído!")

if __name__ == "__main__":
    main()
