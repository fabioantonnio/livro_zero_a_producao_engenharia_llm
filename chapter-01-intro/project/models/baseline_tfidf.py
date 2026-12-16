# TF-IDF + LogisticRegression (scikit-learn)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
import os

def treinar_baseline_tfidf(X_train, y_train, X_val, y_val):
    """Treina baseline TF-IDF + Regressão Logística."""
    
    # Criar pipeline: TF-IDF + Regressão Logística
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # Treinar
    print("🔄 Treinando TF-IDF + LogisticRegression...")
    pipeline.fit(X_train, y_train)
    
    # Avaliar no treino
    train_pred = pipeline.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    
    # Avaliar na validação
    val_pred = pipeline.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    val_f1 = f1_score(y_val, val_pred, average='macro')
    
    print(f"✅ Train Accuracy: {train_acc:.4f}")
    print(f"✅ Val Accuracy: {val_acc:.4f}")
    print(f"✅ Val F1-macro: {val_f1:.4f}")
    
    # Relatório detalhado
    print("\n📊 Relatório de classificação (Val):")
    print(classification_report(y_val, val_pred))
    
    # Salvar modelo
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/baseline_tfidf.pkl")
    print("💾 Modelo salvo em models/baseline_tfidf.pkl")
    
    return pipeline

if __name__ == "__main__":
    # Exemplo de uso (será chamado pelo train.py)
    pass
