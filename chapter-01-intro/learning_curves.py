# file: chapter-01-intro/learning_curves.py
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend não-interativo para CI/servidores
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

np.random.seed(42)  # Reprodutibilidade completa

X, y = make_classification(n_samples=5000, n_features=20, n_informative=10, random_state=42)
# max_depth=5 proposital para demonstrar underfitting (curva de aprendizado clara)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10), 
    scoring='accuracy', n_jobs=-1, random_state=42
)

train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_mean, 'o-', label='Train', color='#2C3E50')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='#2C3E50')
plt.plot(train_sizes, val_mean, 's-', label='Validation', color='#E74C3C')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color='#E74C3C')
plt.xlabel('Tamanho do treino')
plt.ylabel('Accuracy')
plt.title('Curva de Aprendizado - Random Forest (max_depth=5, underfitting proposital)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('learning_curve.png', dpi=150)
print("✅ learning_curve.png salvo")
