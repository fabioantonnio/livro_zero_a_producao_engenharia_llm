# MLP em embeddings pré-treinados (sentence-transformers)
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
import os

def gerar_embeddings(textos, modelo_nome="sentence-transformers/all-MiniLM-L6-v2"):
    """Gera embeddings para uma lista de textos usando sentence-transformers."""
    from sentence_transformers import SentenceTransformer
    
    print(f"🔄 Carregando modelo {modelo_nome}...")
    model = SentenceTransformer(modelo_nome)
    
    print(f"🔄 Gerando embeddings para {len(textos)} textos...")
    embeddings = model.encode(textos, show_progress_bar=True)
    
    return embeddings

def treinar_baseline_mlp(X_train_emb, y_train, X_val_emb, y_val):
    """Treina MLP sobre embeddings pré-treinados."""
    
    print("🔄 Treinando MLP sobre embeddings...")
    
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=32,
        learning_rate='adaptive',
        max_iter=500,
        random_state=42,
        verbose=True
    )
    
    mlp.fit(X_train_emb, y_train)
    
    # Avaliar
    train_pred = mlp.predict(X_train_emb)
    train_acc = accuracy_score(y_train, train_pred)
    
    val_pred = mlp.predict(X_val_emb)
    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred, average='macro')
    
    print(f"✅ Train Accuracy: {train_acc:.4f}")
    print(f"✅ Val Accuracy: {val_acc:.4f}")
    print(f"✅ Val F1-macro: {val_f1:.4f}")
    
    print("\n📊 Relatório de classificação (Val):")
    print(classification_report(y_val, val_pred))
    
    # Salvar modelo
    os.makedirs("models", exist_ok=True)
    joblib.dump(mlp, "models/baseline_mlp.pkl")
    print("💾 Modelo salvo em models/baseline_mlp.pkl")
    
    return mlp

if __name__ == "__main__":
    pass
