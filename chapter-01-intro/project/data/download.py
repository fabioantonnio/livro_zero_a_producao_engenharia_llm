# Baixa e salva splits estratificados do Banking77
from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
import os

def download_and_save():
    """Baixa o dataset Banking77 e salva splits estratificados em Parquet."""
    print("📥 Baixando dataset Banking77...")
    ds = load_dataset("PolyAI/banking77")
    
    # Converter para DataFrame — o dataset tem apenas splits 'train' e 'test'
    train_df = pd.DataFrame(ds['train'])
    test_df  = pd.DataFrame(ds['test'])
    
    # Partir o treino em treino/validação estratificado (90% treino, 10% validação)
    train_df, val_df = train_test_split(
        train_df, test_size=0.1, random_state=42, stratify=train_df['label']
    )
    
    # Criar diretório de dados
    os.makedirs("data", exist_ok=True)
    
    # Salvar em Parquet
    train_df.to_parquet("data/train.parquet", index=False)
    val_df.to_parquet("data/val.parquet", index=False)
    test_df.to_parquet("data/test.parquet", index=False)
    
    print(f"✅ Train: {len(train_df)} amostras")
    print(f"✅ Val: {len(val_df)} amostras")
    print(f"✅ Test: {len(test_df)} amostras")
    print("💾 Arquivos salvos em data/")

if __name__ == "__main__":
    download_and_save()
