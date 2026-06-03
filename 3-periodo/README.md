
# Pipeline de RAG Offline: Otimização para Hardware Limitado

## Objetivo
Este repositório contém a resolução da Atividade Obrigatória do Período 3 do processo Trainee da IEEE Computational Intelligence Society (CIS). O sistema implementa um pipeline funcional de **Retrieval-Augmented Generation (RAG)** focado em responder a perguntas em linguagem natural baseando-se no dataset da Wikipédia em Português (Brasil).

## Arquitetura e Tomada de Decisão (Design System)

A construção de aplicações de Inteligência Artificial Generativa frequentemente esbarra no limite físico do hardware. O desenvolvimento deste RAG foi inteiramente moldado pelas restrições da máquina host (Processador i5 sem GPU dedicada e apenas 8GB de RAM total).

Para evitar o colapso de memória (paginação) e gargalos de CPU durante a inferência, a arquitetura foi propositalmente desacoplada em duas etapas isoladas:

### 1. Motor de Ingestão e Vetorização (`1_preparar_base.py`)
Em vez de carregar dados e calcular tensores em tempo de execução, este script atua como um processo *batch* executado uma única vez.
* **Amostragem Estratégica:** O dataset `TucanoBR/wikipedia-PT` possui mais de 1 milhão de registros e 1.69 GB de texto puro. O processamento integral excederia a RAM disponível. Foi utilizada uma amostragem de 20.000 artigos para garantir diversidade semântica mantendo a estabilidade do sistema.
* **Embedding:** Utilizou-se o modelo `all-MiniLM-L6-v2` (via `sentence-transformers`), escolhido pela sua eficiência em CPU.
* **Persistência:** O espaço vetorial gerado não é descartado. Ele é salvo fisicamente no disco rígido utilizando o **FAISS** (Facebook AI Similarity Search), reduzindo o tempo de carregamento em execuções futuras de minutos para milissegundos.

### 2. Motor de Inferência e LLM (`2_chat_local.py`)
O módulo de conversação carrega o banco de dados pré-processado diretamente do HD.
* **Geração Augmentada (LLM):** O sistema utiliza o modelo **Llama 3.2 (3B)**. A escolha por um SLM (*Small Language Model*) rodando via `Ollama` garante que os pesos do modelo (aprox. 2GB) caibam perfeitamente na RAM, rodando offline e garantindo total privacidade e controle sobre o fluxo de tokens.

## Stack Tecnológica
* **Linguagem:** Python 3.12
* **NLP & Embeddings:** `sentence-transformers`
* **Busca Vetorial:** `faiss-cpu`
* **Manipulação de Dados:** `pandas`, `numpy`, `datasets` (Hugging Face)
* **LLM Server:** `Ollama` (Offline / Localhost)

## Exemplo de funcionamento
![alt text](image.png)
---
![alt text](image-2.png)
## Como Executar

**1. Instalação de Dependências:**
```bash
pip install datasets sentence-transformers faiss-cpu pandas numpy requests

```
- Instale o ollama
[Link para download do ollama](https://ollama.com/download)

**2. Inicialize o Servidor Ollama (Em segundo plano):**

```bash
ollama run llama3.2

```

**3. Gere o Índice Vetorial (Execute apenas uma vez):**

```bash
python preparar_base.py

```

*(Aguarde a finalização. Os arquivos `meu_indice.faiss` e `meus_textos.pkl` serão gerados na raiz do projeto).*

**4. Interaja com o Modelo:**
(Em outro terminal) Execute o script e digite uma pergunta no terminal.
```bash
python chat_local.py

```