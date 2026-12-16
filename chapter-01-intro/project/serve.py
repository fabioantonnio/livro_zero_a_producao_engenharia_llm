# FastAPI / Gradio demo
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

app = FastAPI(title="Classificador de Intenção Bancária")

class TextoEntrada(BaseModel):
    texto: str

class PredicaoSaida(BaseModel):
    intencao: str
    confianca: float

# Carregar modelo na inicialização
modelo = None
@app.on_event("startup")
def carregar_modelo():
    global modelo
    modelo_path = "models/baseline_tfidf.pkl"
    if os.path.exists(modelo_path):
        modelo = joblib.load(modelo_path)
        print("✅ Modelo carregado com sucesso")
    else:
        print("⚠️  Modelo não encontrado. Treine primeiro com: python train.py --model tfidf")

@app.get("/")
def root():
    return {"mensagem": "Classificador de Intenção Bancária - API"}

@app.post("/prever", response_model=PredicaoSaida)
def prever_entrada(entrada: TextoEntrada):
    if modelo is None:
        return {"intencao": "erro", "confianca": 0.0}
    
    predicao = modelo.predict([entrada.texto])[0]
    
    # Tentar obter probabilidade
    try:
        probas = modelo.predict_proba([entrada.texto])[0]
        confianca = float(max(probas))
    except:
        confianca = 1.0
    
    return {"intencao": predicao, "confianca": confianca}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
