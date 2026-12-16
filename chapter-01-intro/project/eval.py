# Métricas + matriz confusão + error analysis
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

def avaliar_modelo(modelo_path, X_test, y_test):
    """Avalia um modelo salvo e gera relatório completo."""
    
    print(f"🔄 Carregando modelo de {modelo_path}...")
    modelo = joblib.load(modelo_path)
    
    # Predições
    y_pred = modelo.predict(X_test)
    
    # Métricas
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"✅ Test Accuracy: {acc:.4f}")
    print(f"✅ Test F1-macro: {f1:.4f}")
    
    # Relatório detalhado
    print("\n📊 Relatório de classificação:")
    print(classification_report(y_test, y_pred))
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot da matriz de confusão (top 10 classes mais confundidas)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues')
    plt.title('Matriz de Confusão')
    plt.xlabel('Predito')
    plt.ylabel('Real')
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/matriz_confusao.png", dpi=150)
    print("💾 Matriz de confusão salva em results/matriz_confusao.png")
    
    # Error Analysis: top-10 classes mais confundidas
    print("\n🔍 Error Analysis - Top classes mais confundidas:")
    # Aqui você poderia analisar quais classes mais se confundem
    
    return acc, f1

if __name__ == "__main__":
    import sys
    X_test = pd.read_parquet("data/test.parquet")['text'].tolist()
    y_test = pd.read_parquet("data/test.parquet")['label'].tolist()
    
    modelo = sys.argv[1] if len(sys.argv) > 1 else "models/baseline_tfidf.pkl"
    avaliar_modelo(modelo, X_test, y_test)
