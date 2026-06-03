import pandas as pd
import faiss
import requests
from sentence_transformers import SentenceTransformer

print("...[1/3] Carregando a base de conhecimento do HD instantaneamente...")
# O segredo da velocidade: não precisamos recalcular nada!
indice_faiss = faiss.read_index("meu_indice.faiss")
df_wiki = pd.read_pickle("meus_textos.pkl")

# Carregamos apenas o gerador de embeddings para transformar a PERGUNTA do usuário em matemática
modelo_embedding = SentenceTransformer('all-MiniLM-L6-v2')

def buscar_contexto(pergunta, k=3):
    """Busca os artigos no FAISS carregado da memória."""
    vetor_pergunta = modelo_embedding.encode([pergunta]).astype('float32')
    distancias, indices = indice_faiss.search(vetor_pergunta, k)
    textos_recuperados = df_wiki.iloc[indices[0]]['texto_curto'].tolist()
    return "\n\n---\n\n".join(textos_recuperados)

def gerar_resposta_ollama(pergunta, contexto):
    """Envia a pergunta para o Ollama local com tratamento de erros."""
    prompt = f"""Você é um assistente analítico. Responda à pergunta baseando-se APENAS nos textos de contexto abaixo, em Português do Brasil.
    
    Contexto da Wikipédia:
    {contexto}
    
    Pergunta do Usuário: {pergunta}
    Resposta:"""
    
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False 
    }
    
    resposta = requests.post(url, json=payload)
    resposta_json = resposta.json()
    
    if 'response' not in resposta_json:
        print("\nErro retornado pelo servidor do Ollama:")
        print(resposta_json) 
        return "Não foi possível obter resposta do modelo local devido a um erro no servidor Ollama."
        
    return resposta_json['response']

# EXECUÇÃO DO CHAT
pergunta_usuario = input("Faça uma pergunta: ")

print("...[2/3] Buscando os textos relevantes...")
contexto_recuperado = buscar_contexto(pergunta_usuario)

print("...[3/3] Enviando para o Llama 3.2 local pensar (Aguarde alguns segundos)...")
resposta_final = gerar_resposta_ollama(pergunta_usuario, contexto_recuperado)

print("\n" + "="*60)
print("...RESPOSTA DO RAG LOCAL:")
print("="*60)
print(resposta_final)
print("="*60)