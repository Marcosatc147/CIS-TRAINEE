import pandas as pd
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss

print("...1. Baixando 1000 artigos da Wikipédia...")
dataset = load_dataset("TucanoBR/wikipedia-PT", split='train[:1000]')
df_wiki = pd.DataFrame(dataset)
df_wiki['texto_curto'] = df_wiki['text'].str[:1000]

print("...2. Gerando embeddings (Isso vai levar um tempinho...)")
modelo_embedding = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = modelo_embedding.encode(df_wiki['texto_curto'].tolist(), show_progress_bar=True)
embeddings = np.array(embeddings).astype('float32')

print("...3. Criando e SALVANDO o índice FAISS...")
indice_faiss = faiss.IndexFlatL2(embeddings.shape[1])
indice_faiss.add(embeddings)

# Salvar no disco para garantir maior velocidade
faiss.write_index(indice_faiss, "meu_indice.faiss")
df_wiki.to_pickle("meus_textos.pkl")

print("✅ Tudo salvo no HD! Você NÃO precisa mais rodar este script.")