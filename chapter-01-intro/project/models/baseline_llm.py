# Few-shot com GPT-4o-mini / Llama-3.1-8B
import json
import os

def prompt_few_shot(texto, exemplos):
    """Cria um prompt few-shot para classificação de intenção."""
    
    exemplos_formatados = ""
    for ex in exemplos:
        exemplos_formatados += f"Texto: {ex['texto']}\nIntenção: {ex['intencao']}\n\n"
    
    prompt = f"""Você é um classificador de intenções bancárias. Leia o texto e responda APENAS com a intenção correta.

{exemplos_formatados}Texto: {texto}
Intenção:"""
    
    return prompt

def classificar_com_llm(texto, exemplos, cliente_llm=None):
    """Classifica texto usando um LLM com few-shot."""
    
    prompt = prompt_few_shot(texto, exemplos)
    
    if cliente_llm is None:
        # Modo simulado - retorna exemplo para o usuário entender como funciona
        print("⚠️  Nenhum cliente LLM configurado. Este é um exemplo de prompt:")
        print(prompt)
        return "simulado"
    
    # Aqui você integraria com OpenAI, Anthropic, etc.
    # resposta = cliente_llm.chat.completions.create(...)
    # return resposta.choices[0].message.content
    
    raise NotImplementedError("Configure um cliente LLM para usar esta função.")

if __name__ == "__main__":
    # Exemplos few-shot
    exemplos = [
        {"texto": "Como bloquear meu cartão?", "intencao": "bloquear_cartao"},
        {"texto": "Qual meu saldo?", "intencao": "consultar_saldo"},
        {"texto": "Quero abrir conta", "intencao": "abrir_conta"}
    ]
    
    texto_teste = "Preciso bloquear meu cartão de crédito"
    prompt = prompt_few_shot(texto_teste, exemplos)
    print("📝 Prompt gerado:")
    print(prompt)
