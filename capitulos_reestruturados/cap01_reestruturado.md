---
chapter: 1
title: "O que é Inteligência Artificial?"
part: 1
order: 1
estimated_reading_time: "90 min"
code_dir: "chapter-01-intro"
prerequisites: []
learning_objectives:
  - Distinguir IA, ML, DL, IA Generativa
  - Classificar problemas em: supervisionado, não-supervisionado, reforço, auto-supervisionado
  - Entender a linhagem histórica: Turing → Perceptron → Backprop → AlexNet → Transformers → LLMs
  - Identificar componentes de um sistema de ML: dados, modelo, perda, otimizador, avaliação
  - Mapear problemas reais para tipologia de ML
key_concepts:
  - Inteligência Artificial (IA) vs Aprendizado de Máquina (ML) vs Deep Learning (DL)
  - Aprendizado supervisionado, não-supervisionado, por reforço, auto-supervisionado
  - Generalização, overfitting, underfitting, viés-variância
  - Pipeline de ML: dados → features → modelo → treino → eval → deploy
  - Benchmarks e métricas: accuracy, F1, perplexity, BLEU, MMLU
---

# Capítulo 1: O que é Inteligência Artificial?

> 💡 **Conceito-chave**: *Inteligência Artificial é o campo da ciência da computação dedicado a criar sistemas que realizem tarefas que, se feitas por humanos, exigiriam inteligência. Aprendizado de Máquina é a subárea onde o sistema **aprende padrões dos dados** em vez de seguir regras programadas explicitamente.*

> 📚 **Este livro**: *Do Zero à Produção: Engenharia de LLMs — uma jornada de 20 capítulos do conceito à produção enterprise*  
> 📦 **Código completo**: https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm  
> 📁 **Pasta deste capítulo**: `chapter-01-intro/`

---

## 1.0 O que você precisa para rodar os códigos deste capítulo

Antes de começar, é importante ter o ambiente de computação preparado. Todos os códigos deste livro são escritos em **Python**, e você precisará das seguintes ferramentas instaladas no seu computador:

| Item | O que é | Para que serve | Como instalar |
|------|---------|----------------|---------------|
| **Python** | Linguagem de programação | Executar todos os códigos do livro | Baixe em python.org e instale |
| **pip** | Gerenciador de pacotes do Python | Instalar bibliotecas externas | Já vem com o Python |
| **NumPy** | Biblioteca para cálculos numéricos | Operações com vetores e matrizes | `pip install numpy` |
| **pandas** | Biblioteca para manipulação de dados | Trabalhar com tabelas e datasets | `pip install pandas` |
| **matplotlib** | Biblioteca para criar gráficos | Plotar curvas de aprendizado e visualizações | `pip install matplotlib` |
| **scikit-learn** | Biblioteca de machine learning | Algoritmos clássicos de ML (ex: Random Forest) | `pip install scikit-learn` |
| **Jupyter Notebook** | Ambiente interativo de código | Executar códigos célula por célula | `pip install notebook` |
| **PyTorch** | Framework de deep learning | Construir e treinar redes neurais | `pip install torch` |

> 💡 **Na Prática**: Se você nunca programou em Python, não se preocupe. Os códigos deste livro são comentados linha a linha, e você pode copiá-los e colá-los diretamente no seu editor ou no Jupyter Notebook. Comece instalando apenas o Python e o pip, e vá adicionando as outras bibliotecas conforme for precisando em cada capítulo.

Para verificar se o Python está instalado, abra o terminal (Prompt de Comando no Windows ou Terminal no Mac/Linux) e digite:

```bash
python --version
```

Se aparecer uma versão (ex: Python 3.11.5), você já tem o Python instalado. Caso contrário, baixe e instale em [python.org](https://python.org).

Para instalar uma biblioteca, digite no terminal:

```bash
pip install nome_da_biblioteca
```

Exemplo: `pip install numpy`

---

## 1.1 Definições: IA ⊃ ML ⊃ DL ⊃ IA Generativa

Antes de entrar nos detalhes técnicos, vamos entender os quatro termos que você vai encontrar repetidamente neste livro. Eles são como um conjunto de caixas, uma dentro da outra:

<figure>
  <pre><code>graph TD
    AI[Inteligência Artificial]
    ML[Aprendizado de Máquina]
    DL[Deep Learning]
    GenAI[IA Generativa]
    
    AI --> ML
    ML --> DL
    DL --> GenAI
  </code></pre>
  <figcaption>Figura 1: IA é o campo mais amplo; dentro dele está o ML; dentro do ML está o DL; dentro do DL está a IA Generativa.</figcaption>
</figure>

Pense nisso como um conjunto de bolsos, um dentro do outro:

**Tabela 1 — Os quatro níveis de IA**

| Campo | O que significa em palavras simples | Exemplo clássico | Exemplo moderno |
|-------|-------------------------------------|------------------|-----------------|
| **IA**<sup>1</sup> | Qualquer sistema que "pareça inteligente", ou seja, que consiga realizar uma tarefa que, se feita por uma pessoa, exigiria raciocínio. | Deep Blue (xadrez, 1997), sistemas especialistas | Agentes autônomos, chatbots |
| **ML**<sup>2</sup> | O sistema **aprende sozinho** a função que transforma a entrada $X$ na saída $Y$, olhando para exemplos $(x_i, y_i)$, em vez de ter regras escritas à mão por um programador. | Regressão linear, Random Forest, SVM | XGBoost, LightGBM, scikit-learn |
| **DL**<sup>3</sup> | Aprendizado de Máquina que usa **camadas** de aprendizado (como camadas de uma cebola) para descobrir sozinho a representação dos dados. | LeNet-5 (1998), AlexNet (2012) | ResNet, Transformers, CNNs modernas |
| **IA Generativa**<sup>4</sup> | DL que aprende a **criar (gerar)** coisas novas — textos, imagens, áudio, vídeo — em vez de apenas classificar ou prever. | VAE (2013), GAN (2014), PixelRNN | GPT-4, Claude, Gemini, Midjourney, Sora |

<div class="explicacao">
<sup>1</sup> *O que é IA — Inteligência Artificial?*
É o termo mais geral. Significa qualquer programa de computador que simule capacidades humanas de raciocínio, percepção ou tomada de decisão. Não importa se o programa aprende sozinho ou segue regras fixas: se ele faz algo que, feito por um humano, exigiria inteligência, ele é considerado IA.
</div>

<div class="explicacao">
<sup>2</sup> *O que é ML — Aprendizado de Máquina?*
É uma subárea da IA. Em vez de um programador escrever regras à mão ("se o e-mail tem a palavra 'grátis', então é spam"), o computador olha para muitos exemplos e aprende sozinho o padrão. É como mostrar mil fotos de gatos e mil fotos de cachorros para o computador e ele aprender a distinguir um do outro.
</div>

<div class="explicacao">
<sup>3</sup> *O que é DL — Deep Learning (Aprendizado Profundo)?*
É um tipo de ML que usa redes neurais artificiais com muitas camadas. Pense em camadas como filtros: a primeira camada detecta bordas simples, a próxima detecta formas, e as camadas mais profundas detectam objetos inteiros. "Deep" significa "profundo", ou seja, muitas camadas umas sobre as outras.
</div>

<div class="explicacao">
<sup>4</sup> *O que é IA Generativa?*
É um tipo de IA que não se limita a classificar ou prever algo existente. Ela **cria** conteúdo novo: escreve textos, desenha imagens, gera áudio, produz vídeo. Um modelo de classificação diz "esta imagem é de um cachorro"; um modelo generativo cria uma imagem de um cachorro que nunca existiu.
</div>

> 💡 **Na Prática**: A partir de 2024, quando as pessoas dizem "fazer IA" elas quase sempre querem dizer "usar, treinar ou ajustar modelos de Deep Learning". Mas o ML clássico (XGBoost, regressão linear) ainda é muito usado para dados em planilhas (dados tabulares), sistemas de recomendação rápidos e tarefas de baixo custo.

---

## 1.2 A Linhagem Histórica: 7 Marcos Fundamentais

Para entender onde estamos hoje, é útil olhar para os marcos mais importantes da história da IA. Cada um deles resolveu um problema que parecia impossível até então.

**Tabela 2 — Linha do tempo da IA**

| Ano | Marco | O que aconteceu, em palavras simples |
|-----|-------|--------------------------------------|
| 1950 | **Teste de Turing**<sup>5</sup> | Alan Turing propôs uma forma prática de saber se uma máquina é inteligente: se um humano conversando com ela não conseguir distinguir se do outro lado está uma pessoa ou uma máquina, a máquina passa no teste. |
| 1957 | **Perceptron**<sup>6</sup> | Frank Rosenblatt criou o primeiro "neurônio artificial" que podia ser treinado, ou seja, que aprendia com exemplos em vez de só seguir regras fixas. |
| 1986 | **Backpropagation**<sup>7</sup> | Rumelhart, Hinton e Williams criaram um método para treinar redes neurais com muitas camadas, ajustando os erros de trás para frente. |
| 1997 | **LSTM**<sup>8</sup> | Hochreiter e Schmidhuber criaram um tipo de rede neural que "lembra" informações por muito tempo, útil para sequências (como frases ou séries temporais). |
| 2012 | **AlexNet**<sup>9</sup> | Uma rede neural profunda venceu uma grande competição de reconhecimento de imagens (ImageNet), usando placas de vídeo (GPUs) para treinar muito mais rápido. |
| 2017 | **Transformer**<sup>10</sup> | Foi publicado o artigo "Attention Is All You Need", que introduziu uma arquitetura baseada em "atenção" e se tornou a base de quase todos os modelos de linguagem modernos (GPT, BERT, etc.). |
| 2022 | **ChatGPT**<sup>11</sup> | A OpenAI lançou um chatbot baseado em IA generativa que se tornou popular mundialmente, mostrando ao público geral o que os modelos de linguagem podem fazer. |
| 2024 | **o1 (preview)**<sup>12</sup> | Modelo que passa mais tempo "pensando" antes de responder, usando mais computação no momento da resposta (test-time compute). |
| 2025 | **o3 (previsto)**<sup>13</sup> | Sucessor do o1, anunciado no final de 2024, com previsão de lançamento em 2025. |

<div class="explicacao">
<sup>5</sup> *O que é o Teste de Turing?*
Proposto por Alan Turing em 1950, é uma proposta para avaliar se uma máquina exibe comportamento inteligente indistinguível do de um ser humano. Se um pessoa conversa com a máquina (por texto, sem ver quem está do outro lado) e não consegue dizer se está falando com um humano ou com um computador, a máquina passa no teste.
</div>

<div class="explicacao">
<sup>6</sup> *O que é o Perceptron?*
Criado por Frank Rosenblatt em 1957, é o primeiro modelo de neurônio artificial que podia ser treinado. É considerado o ancestral das redes neurais modernas. Antes dele, os programas só seguiam regras fixas; com o Perceptron, a máquina começou a aprender com exemplos.
</div>

<div class="explicacao">
<sup>7</sup> *O que é Backpropagation?*
É um algoritmo de 1986 que permite treinar redes neurais com muitas camadas. Funciona assim: o modelo faz uma previsão, vê o quanto errou, e então propaga esse erro de trás para frente (da última camada até a primeira), ajustando os "pesos" de cada neurônio para reduzir o erro na próxima tentativa.
</div>

<div class="explicacao">
<sup>8</sup> *O que é LSTM?*
Long Short-Term Memory (memória de curto e longo prazo) é um tipo de rede neural recorrente criada em 1997. Diferente das redes neurais comuns, ela consegue "lembrar" informações de muito tempo atrás, o que é essencial para entender sequências como frases, áudios ou séries temporais (ex: preço de ações ao longo do dia).
</div>

<div class="explicacao">
<sup>9</sup> *O que é AlexNet?*
É uma arquitetura de rede neural convolucional que venceu a competição ImageNet em 2012. Marcou o renascimento do Deep Learning porque mostrou que redes profundas, treinadas com placas de vídeo (GPUs) e muitos dados, podiam superar métodos tradicionais de reconhecimento de imagem.
</div>

<div class="explicacao">
<sup>10</sup> *O que é Transformer?*
É uma arquitetura de rede neural introduzida em 2017 no artigo "Attention Is All You Need". Baseia-se no mecanismo de "atenção", que permite ao modelo focar nas partes mais importantes de uma frase quando está processando outra parte. É a base de quase todos os modelos de linguagem modernos, como GPT e BERT.
</div>

<div class="explicacao">
<sup>11</sup> *O que é ChatGPT?*
É um modelo de linguagem conversacional da OpenAI, lançado em 2022. Foi o primeiro a popularizar a IA generativa para o grande público, permitindo que qualquer pessoa conversasse com um modelo de IA de forma natural.
</div>

<div class="explicacao">
<sup>12</sup> *O que é o1?*
É um modelo da OpenAI (versão preview em 2024) que usa mais tempo de computação no momento da inferência (quando o modelo está respondendo) para "raciocinar" antes de dar a resposta final. Em vez de responder imediatamente, ele passa mais tempo pensando no problema.
</div>

<div class="explicacao">
<sup>13</sup> *O que é o3?*
É o sucessor anunciado do o1, com previsão de lançamento em 2025. Foi anunciado no final de 2024 como uma evolução do modelo o1.
</div>

### 1.2.1 Por que 2012 (AlexNet) mudou tudo?

Até 2012, as redes neurais profundas já existiam na teoria, mas não eram usadas na prática porque treinar elas era muito lento e caro. O AlexNet mostrou que, com três ingredientes, era possível obter resultados muito melhores que os métodos tradicionais:

1. **Dados**: O ImageNet tinha 1,2 milhão de imagens divididas em 1.000 classes — uma escala nunca vista antes.
2. **Hardware**: Duas GPUs GTX 580 permitiram treinar em cerca de 6 dias, algo que levaria meses em um processador comum (CPU).
3. **Truques de engenharia**: ReLU (uma função que não "satura", ou seja, não trava o aprendizado), Dropout (uma técnica que evita que o modelo decore os dados de treino), Data Augmentation (criar variações das imagens de treino) e SGD com momentum (um otimizador mais eficiente).

O resultado foi um erro de 15,3% nos 5 primeiros lugares, contra 26,2% do melhor método tradicional da época (SIFT + Fisher Vector).

> ⚠️ **Erro Comum**: "Deep Learning funcionou porque redes profundas são mágicas."
> 💡 **Na Prática**: Funcionou porque **escala de dados + computação + truques de otimização** permitiram treinar redes que *já existiam conceitualmente* (LeCun, 1989). A inovação principal não foi a arquitetura em si — foi a **engenharia de sistemas** que tornou o treino viável.

---

## 1.3 Taxonomia de Aprendizado: As 4 Famílias

Nem todo problema de IA se resolve do mesmo jeito. Existem quatro "famílias" de aprendizado, e cada uma é adequada para um tipo diferente de problema. Conhecer essas famílias ajuda você a escolher a ferramenta certa para cada situação.

### 1.3.1 Supervisionado: $(X, Y) \to f_\theta$

No aprendizado supervisionado, você tem exemplos com **entrada e resposta já sabidas**. É como um aluno que faz exercícios com o gabarito ao lado: ele tenta responder e, se erra, olha o gabarito e corrige.

**Tabela 3 — Tipos de aprendizado supervisionado**

| Tipo | Entrada $X$ | Saída $Y$ | Exemplos |
|------|-------------|-----------|----------|
| **Classificação**<sup>14</sup> | Vetor, imagem ou texto | Classe discreta (ex: "spam" ou "não spam") | Detecção de spam, ImageNet, diagnóstico médico |
| **Regressão**<sup>15</sup> | Vetor, imagem ou texto | Valor contínuo (ex: preço, temperatura) | Preço de imóvel, temperatura, tempo de entrega |
| **Estruturado** | Sequência ou grafo | Sequência ou grafo | Tradução (seq2seq), parsing, geração de código |

<div class="explicacao">
<sup>14</sup> *O que é Classificação?*
É uma tarefa de ML em que o modelo prevê a qual classe (categoria) um exemplo pertence. Exemplos: spam/não-spam, gato/cachorro, doente/saudável. A saída é sempre uma categoria discreta, não um número.
</div>

<div class="explicacao">
<sup>15</sup> *O que é Regressão?*
É uma tarefa de ML em que o modelo prevê um número contínuo. Exemplos: preço de uma casa, temperatura amanhã, tempo de entrega de um pedido. A saída pode ser qualquer valor numérico dentro de um intervalo.
</div>

**Perda típica**<sup>16</sup>: Cross-Entropy (para classificação), MSE/MAE (para regressão), CTC (para sequências).

<div class="explicacao">
<sup>16</sup> *O que é "perda" (loss)?*
Imagine que você está jogando dardos. A "perda" é a distância entre onde o dardo caiu e o alvo. No machine learning, a perda é um número que diz "quão errado" o modelo está. O objetivo do treino é fazer essa distância ser a menor possível.
</div>

---

### 1.3.2 Não-Supervisionado: $X \to$ estrutura latente

No aprendizado não-supervisionado, você só tem **entrada**, sem resposta pronta. O modelo precisa descobrir sozinho padrões ou estrutura nos dados. É como dar uma caixa de brinquedos misturados para uma criança e pedir para ela agrupar por cor, sem dizer quais são as cores.

**Tabela 4 — Tarefas de aprendizado não-supervisionado**

| Tarefa | Objetivo | Exemplos |
|--------|----------|----------|
| **Clustering**<sup>17</sup> | Agrupar itens similares | K-means, DBSCAN, segmentação de clientes |
| **Redução de dimensionalidade**<sup>18</sup> | Comprimir preservando a estrutura | PCA, t-SNE, UMAP, autoencoders |
| **Deteção de anomalias** | Encontrar outliers (itens estranhos) | Fraude, falha de equipamento |
| **Modelagem de densidade** | Aprender a distribuição $P(X)$ | GANs, VAEs, Normalizing Flows, Diffusion |

<div class="explicacao">
<sup>17</sup> *O que é Clustering (Agrupamento)?*
É uma técnica não-supervisionada que agrupa exemplos similares em clusters (grupos), sem rótulos pré-definidos. O modelo sozinho descobre quais itens se parecem entre si. Exemplo: agrupar clientes por comportamento de compra, sem saber antecipadamente quais grupos existem.
</div>

<div class="explicacao">
<sup>18</sup> *O que é Redução de dimensionalidade?*
É uma técnica que reduz o número de variáveis (dimensões) de um dataset, mantendo as informações mais importantes. Imagine ter uma planilha com 100 colunas e conseguir resumir tudo em 5 colunas sem perder as informações essenciais. Exemplos: PCA, t-SNE, UMAP.
</div>

---

### 1.3.3 Por Reforço (RL): Agente ↔ Ambiente

No aprendizado por reforço, um **agente** interage com um **ambiente**. Ele toma ações, recebe recompensas (ou penalidades) e aprende a maximizar a recompensa acumulada ao longo do tempo. É como treinar um cachorro: você dá um petisco quando ele faz algo certo e nada quando erra.

```mermaid
graph LR
    Agent[Agente / Política π(a|s)] -->|Ação a_t| Env[Ambiente]
    Env -->|Recompensa r_t, Próximo estado s_{t+1}| Agent
```

- **Objetivo**: Maximizar a recompensa acumulada $\mathbb{E}[\sum_t \gamma^t r_t]$<sup>19</sup>
- **Componentes**: Estado $s$<sup>20</sup>, Ação $a$<sup>21</sup>, Recompensa $r$<sup>22</sup>, Política $\pi$<sup>23</sup>, Função de valor $V/Q$<sup>24</sup>
- **Paradigmas**: Model-free (DQN, PPO, SAC)<sup>25</sup>, Model-based (AlphaZero, Dreamer)
- **Aplicações**: Jogos (Go, StarCraft), robótica, RLHF (alinhamento de LLMs), trading

<div class="explicacao">
<sup>19</sup> *O que é Recompensa acumulada?*
É a soma de todas as recompensas que o agente recebe ao longo do tempo. Valores futuros podem valer menos que valores imediatos (isso é chamado de "desconto"). O agente quer maximizar essa soma total, não apenas a recompensa de cada passo individual.
</div>

<div class="explicacao">
<sup>20</sup> *O que é Estado (s)?*
É a descrição da situação atual do ambiente. Exemplos: a posição de uma peça no tabuleiro de xadrez, o texto atual de uma conversa, a leitura de sensores de um robô.
</div>

<div class="explicacao">
<sup>21</sup> *O que é Ação (a)?*
É o que o agente decide fazer em um dado estado. Exemplos: mover uma peça no tabuleiro, gerar uma palavra em uma frase, girar o volante de um carro autônomo.
</div>

<div class="explicacao">
<sup>22</sup> *O que é Recompensa (r)?*
É o feedback positivo ou negativo que o ambiente dá ao agente após uma ação. Se o agente faz algo bom, recebe uma recompensa positiva (petisco). Se faz algo ruim, recebe uma penalidade (recompensa negativa).
</div>

<div class="explicacao">
<sup>23</sup> *O que é Política (π)?*
É a regra que o agente segue para decidir qual ação tomar em cada estado. É basicamente o "cérebro" do agente: dado o estado atual, qual ação eu deveria tomar?
</div>

<div class="explicacao">
<sup>24</sup> *O que é Função de valor (V/Q)?*
É uma estimação de quão "bom" é um estado ou uma ação. Ela responde: "se eu estiver neste estado, quanto recompensa futura espero obter?" ou "se eu tomar esta ação neste estado, quanto recompensa futura espero obter?"
</div>

<div class="explicacao">
<sup>25</sup> *O que é Model-free vs Model-based?*
Model-free: o agente aprende diretamente com a experiência, sem tentar entender como o ambiente funciona. Model-based: o agente constrói um modelo do ambiente (uma espécie de "simulador") para planejar suas ações com antecedência.
</div>

> 💡 **Na Prática**: RL puro é **notoriamente instável e exige muitos exemplos** (sample-inefficient). Em LLMs, usamos **RLHF** (Reward Model + PPO)<sup>26</sup> ou **DPO** (Direct Preference Optimization, sem Reward Model)<sup>27</sup> — não RL "do zero".

<div class="explicacao">
<sup>26</sup> *O que é RLHF?*
Reinforcement Learning from Human Feedback (Aprendizado por Reforço com Feedback Humano). É um método usado para alinhar LLMs às preferências humanas. Humanos avaliam respostas do modelo, e essas avaliações são usadas para treinar o modelo a responder melhor.
</div>

<div class="explicacao">
<sup>27</sup> *O que é DPO?*
Direct Preference Optimization (Otimização Direta de Preferências). É um método de alinhamento de LLMs que otimiza preferências diretamente, sem precisar de um modelo de recompensa separado. É mais simples e estável que o RLHF tradicional.
</div>

---

### 1.3.4 Auto-Supervisionado (Self-Supervised): O Melhor dos Dois Mundos

> 💡 **Ideia central**: Criar *rótulos* a partir dos próprios dados — **sem anotação humana**.

É como se o modelo criasse seus próprios exercícios e gabaritos a partir do texto que já tem. Por exemplo, ele pode esconder uma palavra de uma frase e tentar adivinhar qual é, usando o contexto ao redor.

**Tabela 5 — Paradigmas de aprendizado auto-supervisionado**

| Paradigma | Tarefa Proxy ("Pretext Task") | Modelo Resultante |
|-----------|-------------------------------|-------------------|
| **Masked Language Modeling**<sup>28</sup> | Prever tokens mascarados | BERT, RoBERTa, DeBERTa |
| **Next Token Prediction**<sup>29</sup> | Prever próximo token | GPT, LLaMA, Qwen, Gemma |
| **Contrastive (Image-Text)**<sup>30</sup> | Alinhar imagem + texto | CLIP, SigLIP, BLIP |
| **Masked Autoencoding**<sup>31</sup> | Reconstruir patches mascarados | MAE, BEiT, VideoMAE |
| **Denoising**<sup>32</sup> | Recuperar original de versão corrompida | Diffusion, BART, T5 |

**Por que domina hoje?**

1. **Dados ilimitados**: Common Crawl, The Pile, YouTube, GitHub — trilhões de tokens<sup>33</sup>
2. **Representações universais**: As features aprendidas servem para *qualquer* tarefa posterior
3. **Escala**: Lei de potência — mais dados + maior modelo = melhor performance (Scaling Laws)<sup>34</sup>

<div class="explicacao">
<sup>28</sup> *O que é Masked Language Modeling (MLM)?*
É uma tarefa em que o modelo prevê palavras mascaradas em uma frase, usando o contexto ao redor. Exemplo: "O gato está [MASCARADO] no telhado" — o modelo tem que adivinhar que a palavra faltante é "sentado" ou "deitado". É a base do BERT.
</div>

<div class="explicacao">
<sup>29</sup> *O que é Next Token Prediction?*
É uma tarefa em que o modelo prevê o próximo token (palavra ou pedaço de palavra) dado o texto anterior. Exemplo: dado "O gato está", o modelo prevê qual é a próxima palavra. É a base do GPT e de praticamente todos os LLMs modernos.
</div>

<div class="explicacao">
<sup>30</sup> *O que é Contrastive Learning?*
É um aprendizado que ensina o modelo a aproximar representações de pares similares e afastar pares diferentes. Exemplo: o CLIP aprende a aproximar a representação de uma imagem de um cachorro com a representação do texto "um cachorro", e afastar a imagem de um gato do texto "um cachorro".
</div>

<div class="explicacao">
<sup>31</sup> *O que é Masked Autoencoding?*
É uma tarefa em que partes da entrada são mascaradas (escondidas) e o modelo deve reconstruí-las. É como o MLM, mas aplicado a imagens ou outros tipos de dados, não apenas texto.
</div>

<div class="explicacao">
<sup>32</sup> *O que é Denoising?*
É uma tarefa em que o modelo recebe uma versão corrompida dos dados (com ruído, partes faltantes, etc.) e deve recuperar o original. É como tirar manchas de uma foto antiga e restaurar a imagem original.
</div>

<div class="explicacao">
<sup>33</sup> *O que são Tokens?*
São unidades menores de texto em que os modelos de linguagem dividem as palavras. Um token pode ser uma palavra inteira, parte dela ou até um único caractere. Por exemplo, a palavra "correndo" pode ser dividida em dois tokens: "corr" e "endo".
</div>

<div class="explicacao">
<sup>34</sup> *O que são Scaling Laws (Leis de Escala)?*
São observações empíricas de que o desempenho de modelos de IA melhora de forma previsível à medida que se aumenta três coisas: a quantidade de dados, o tamanho do modelo e a quantidade de computação usada para treiná-lo. Quanto mais dos três, melhor o modelo tende a ficar.
</div>

---

## 1.4 Anatomia de um Sistema de ML: O Pipeline Universal

Todo projeto de machine learning segue, de forma geral, os mesmos seis estágios. Pense nisso como uma linha de montagem: os dados entram de um lado e saem do outro como um modelo pronto para uso.

### Pipeline Universal de ML (6 Estágios)

**Tabela 6 — O pipeline universal de ML**

| Estágio | O que acontece, em palavras simples | Exemplos de ferramentas/conceitos |
|---------|-------------------------------------|-----------------------------------|
| **1. Dados** | Coletar, limpar, dividir e versionar os dados | Web, logs, sensores; remoção de dados pessoais (PII)<sup>35</sup>; divisão treino/validação/teste; DVC, LakeFS, Delta Lake<sup>36</sup> |
| **2. Features** | Transformar dados brutos em algo que o modelo entenda | Conhecimento de domínio, embeddings<sup>37</sup>; feature store<sup>38</sup>, transformers |
| **3. Modelo** | Escolher a arquitetura e definir a função de perda | CNN<sup>39</sup>, Transformer<sup>40</sup>, MLP<sup>41</sup>, XGBoost<sup>42</sup>; pesos pré-treinados<sup>43</sup>; CE<sup>44</sup>, MSE<sup>45</sup>, Contrastive, RL |
| **4. Treino** | Ajustar o modelo usando um otimizador | AdamW<sup>46</sup>, SGD<sup>47</sup>, Shampoo<sup>48</sup>; schedulers (Cosine, Warmup)<sup>49</sup>; regularização (Dropout, WD)<sup>50</sup>; DDP, FSDP, DeepSpeed, ZeRO<sup>51</sup> |
| **5. Avaliação** | Medir se o modelo realmente aprendeu | Accuracy<sup>52</sup>, F1<sup>53</sup>, AUC<sup>54</sup>, Perplexity<sup>55</sup>, BLEU<sup>56</sup>; validação cruzada; dados nunca vistos; matriz de confusão |
| **6. Produção** | Colocar o modelo para funcionar no mundo real | ONNX<sup>57</sup>, TorchScript<sup>58</sup>, TensorRT<sup>59</sup>; vLLM<sup>60</sup>, TGI<sup>61</sup>, Triton<sup>62</sup>, BentoML<sup>63</sup>; monitoramento de drift<sup>64</sup>, latência, erros |

**Fluxo**: Dados → Features → Modelo → Treino → Avaliação → Produção ⟳ (o retorno vai de volta para Dados)

<div class="explicacao">
<sup>35</sup> *O que são PII (Dados Pessoais Identificáveis)?*
São informações que podem identificar uma pessoa específica: nome, CPF, endereço, telefone, e-mail, etc. Em projetos de ML, é importante remover ou anonimizar esses dados antes de usá-los para treinar modelos, por motivos de privacidade e conformidade legal (como a LGPD no Brasil).
</div>

<div class="explicacao">
<sup>36</sup> *O que são DVC, LakeFS e Delta Lake?*
São ferramentas de versionamento de dados. Assim como o Git versiona código, essas ferramentas versionam datasets, permitindo que você veja quem mudou o que, quando, e volte para versões anteriores se algo der errado.
</div>

<div class="explicacao">
<sup>37</sup> *O que são Features?*
São as características dos dados que o modelo usa para fazer previsões. Se você está prevendo preço de imóveis, as features podem ser: número de quartos, área em metros quadrados, bairro, idade do imóvel. Transformar dados brutos em features úteis é chamado de "engenharia de features".
</div>

<div class="explicacao">
<sup>38</sup> *O que é um Feature Store?*
É um local centralizado onde as features são armazenadas e compartilhadas entre diferentes projetos e modelos. Evita que cada equipe recalcule as mesmas features do zero.
</div>

<div class="explicacao">
<sup>39</sup> *O que é CNN?*
Convolutional Neural Network (Rede Neural Convolucional). É um tipo de rede neural especialmente boa para processar imagens. Ela usa filtros que "varrem" a imagem para detectar padrões locais (bordas, texturas, formas).
</div>

<div class="explicacao">
<sup>40</sup> *O que é Transformer?*
Já explicamos na seção histórica. É uma arquitetura baseada em atenção, usada principalmente para processar texto e se tornou a base dos LLMs.
</div>

<div class="explicacao">
<sup>41</sup> *O que é MLP?*
Multi-Layer Perceptron (Perceptron de Múltiplas Camadas). É o tipo mais simples de rede neural profunda, onde cada neurônio de uma camada está conectado a todos os neurônios da próxima camada. É usado para dados tabulares e como bloco de construção de redes maiores.
</div>

<div class="explicacao">
<sup>42</sup> *O que é XGBoost?*
É um algoritmo de ML clássico baseado em árvores de decisão, muito eficiente para dados tabulares (planilhas). Geralmente vence redes neurais em problemas com dados estruturados e não é tão exigente em termos de computação.
</div>

<div class="explicacao">
<sup>43</sup> *O que são pesos pré-treinados?*
São parâmetros de um modelo que já foram treinados em um dataset grande e podem ser reutilizados como ponto de partida para outra tarefa. Em vez de treinar do zero, você começa com um modelo que já "sabe" muita coisa e ajusta apenas para sua necessidade específica (isso é chamado de transfer learning ou fine-tuning).
</div>

<div class="explicacao">
<sup>44</sup> *O que é CE (Cross-Entropy)?*
Cross-Entropy (Entropia Cruzada) é uma função de perda usada principalmente para problemas de classificação. Mede o quão diferente é a distribuição de probabilidade prevista pelo modelo da distribuição real.
</div>

<div class="explicacao">
<sup>45</sup> *O que é MSE (Mean Squared Error)?*
Mean Squared Error (Erro Quadrático Médio) é uma função de perda usada para regressão. Calcula a média do quadrado da diferença entre o valor previsto e o valor real. Quadrar o erro penaliza mais os erros grandes.
</div>

<div class="explicacao">
<sup>46</sup> *O que é AdamW?*
É um otimizador, ou seja, um algoritmo que ajusta os parâmetros do modelo durante o treino para minimizar a perda. É uma versão melhorada do Adam que inclui decaimento de peso (weight decay) de forma mais correta.
</div>

<div class="explicacao">
<sup>47</sup> *O que é SGD?*
Stochastic Gradient Descent (Descida do Gradiente Estocástico). É o otimizador mais clássico. Ele atualiza os parâmetros do modelo na direção oposta ao gradiente (o vetor que aponta para o aumento do erro), passando ligeiramente pelos dados de cada vez.
</div>

<div class="explicacao">
<sup>48</sup> *O que é Shampoo?*
É um otimizador mais avançado que o Adam e o SGD, projetado para lidar melhor com problemas onde as curvaturas da função de perda são muito diferentes em diferentes direções. É menos comum, mas pode ser mais eficiente em alguns casos.
</div>

<div class="explicacao">
<sup>49</sup> *O que são schedulers (Cosine, Warmup)?*
São métodos que ajustam a taxa de aprendizado (learning rate) durante o treino. O Warmup começa com uma taxa baixa e aumenta gradualmente no início. O Cosine reduz a taxa seguindo uma curva do cosseno, diminuindo lentamente ao longo do treino.
</div>

<div class="explicacao">
<sup>50</sup> *O que é regularização (Dropout, WD)?*
São técnicas para evitar overfitting (superajuste). O Dropout "desliga" aleatoriamente alguns neurônios durante o treino, forçando o modelo a não depender de poucos neurônios. O WD (Weight Decay) penaliza pesos muito grandes, mantendo o modelo mais simples.
</div>

<div class="explicacao">
<sup>51</sup> *O que são DDP, FSDP, DeepSpeed, ZeRO?*
São técnicas de treinamento distribuído, que permitem treinar modelos grandes em múltiplas GPUs ou múltiplos servidores ao mesmo tempo. DDP (Distributed Data Parallel) replica o modelo em cada GPU e divide os dados. FSDP (Fully Sharded Data Parallel) divide também os parâmetros do modelo. DeepSpeed e ZeRO são frameworks da Microsoft que otimizam o uso de memória em treinamento distribuído.
</div>

<div class="explicacao">
<sup>52</sup> *O que é Accuracy (Acurácia)?*
É a fração de previsões corretas entre todas as previsões feitas. Se o modelo fez 100 previsões e acertou 85, a acurácia é 85%. Funciona bem quando as classes estão balanceadas (quantidade similar de exemplos de cada classe).
</div>

<div class="explicacao">
<sup>53</sup> *O que é F1-score?*
É a média harmônica entre precisão e recall. Útil quando há desbalanceamento de classes e você quer equilibrar os dois. Se a precisão é 0,8 e o recall é 0,6, o F1-score é cerca de 0,68.
</div>

<div class="explicacao">
<sup>54</sup> *O que é AUC-ROC?*
Área sob a curva Característica de Operação do Receptor. Mede a capacidade do modelo de separar classes positivas de negativas em diferentes limites de decisão. Valor de 1,0 é perfeito; 0,5 é equivalente a chutar aleatoriamente.
</div>

<div class="explicacao">
<sup>55</sup> *O que é Perplexity (Perplexidade)?*
É uma medida de quão bem um modelo de linguagem prevê uma amostra de texto. Quanto menor a perplexidade, melhor o modelo está prevendo o texto. Pode ser pensado como "quantas palavras o modelo está considerando como próxima palavra possível" — menor número significa que o modelo está mais confiante em sua previsão.
</div>

<div class="explicacao">
<sup>56</sup> *O que é BLEU?*
É uma métrica de sobreposição de n-gramas (sequências de n palavras) usada para avaliar tradução automática. Compara o texto gerado pelo modelo com um texto de referência escrito por um humano. A limitação é que não captura semântica: uma frase perfeitamente correta mas com palavras diferentes da referência recebe nota baixa.
</div>

<div class="explicacao">
<sup>57</sup> *O que é ONNX?*
Open Neural Network Exchange. É um formato aberto para representar modelos de machine learning, permitindo que um modelo treinado em um framework (ex: PyTorch) seja executado em outro (ex: TensorFlow ou um motor de inferência dedicado).
</div>

<div class="explicacao">
<sup>58</sup> *O que é TorchScript?*
É uma representação de modelos PyTorch que pode ser executada fora do Python, tornando o modelo mais rápido e portável para ambientes de produção.
</div>

<div class="explicacao">
<sup>59</sup> *O que é TensorRT?*
É um SDK da NVIDIA para otimizar modelos de deep learning para execução nas GPUs da NVIDIA, focado em inferência rápida e com baixo consumo de memória.
</div>

<div class="explicacao">
<sup>60</sup> *O que é vLLM?*
É um motor de inferência otimizado para LLMs (modelos de linguagem grandes). Ele gerencia eficientemente a memória KV Cache e permite atender muitas requisições simultâneas com alta velocidade.
</div>

<div class="explicacao">
<sup>61</sup> *O que é TGI?*
Text Generation Inference. É um servidor de inferência da Hugging Face otimizado para LLMs, com suporte a streaming, batching contínuo e outras otimizações.
</div>

<div class="explicacao">
<sup>62</sup> *O que é Triton?*
Triton Inference Server é um servidor de inferência de código aberto da NVIDIA que suporta múltiplos frameworks (PyTorch, TensorFlow, ONNX, etc.) e pode servir vários modelos simultaneamente.
</div>

<div class="explicacao">
<sup>63</sup> *O que é BentoML?*
É um framework para construir serviços de ML prontos para produção. Ele empacota modelos com todo o código necessário para executá-los, facilitando o deploy e o monitoramento.
</div>

<div class="explicacao">
<sup>64</sup> *O que é drift?*
Data drift (desvio de dados) ocorre quando os dados que o modelo recebe em produção mudam em relação aos dados de treino. Por exemplo, se um modelo de previsão de vendas foi treinado com dados de verão e começa a receber dados de inverno, o desempenho pode cair porque o padrão mudou.
</div>

> 💡 **Na Prática**: **90% do tempo** em projetos reais vai para **Dados + Features + Eval + Deploy** — não para "arquitetura do modelo". Este livro dedica capítulos iguais a cada etapa.

> 📦 **O que é um "pipeline"?**
> Um pipeline é uma sequência de etapas automatizadas, onde a saída de uma etapa vira a entrada da próxima. É como uma linha de montagem de fábrica: cada estação faz uma tarefa específica e passa o produto adiante.

---

## 1.5 Generalização: O Santo Graal

Generalização é a capacidade de um modelo de se sair bem em dados **novos**, que ele nunca viu durante o treino. É o objetivo principal de todo projeto de machine learning.

### 1.5.1 Trade-off Viés-Variância

Imagine que você está tentando prever o preço de imóveis. O erro do seu modelo pode ser dividido em três partes:

1. **Viés**<sup>65</sup>: erro por o modelo ser muito simples (não consegue capturar o padrão real).
2. **Variância**<sup>66</sup>: erro por o modelo ser muito sensível aos dados específicos de treino (decorou os exemplos em vez de aprender o padrão).
3. **Ruído irredutível**<sup>67</sup>: erro que não dá para eliminar, porque os dados reais têm aleatoriedade inerente.

<div class="explicacao">
<sup>65</sup> *O que é Viés (Bias)?*
É o erro sistemático do modelo por ser muito simplista e não capturar a complexidade real dos dados. Modelo com viés alto erra tanto nos dados de treino quanto nos dados novos porque é "burro demais" para entender o padrão.
</div>

<div class="explicacao">
<sup>66</sup> *O que é Variância?*
É a sensibilidade do modelo a pequenas mudanças nos dados de treino. Modelo com variância alta decorou os exemplos de treino em vez de aprender o padrão geral. Ele acerta quase tudo no treino, mas erra em dados novos.
</div>

<div class="explicacao">
<sup>67</sup> *O que é Ruído irredutível?*
É a parte do erro que não pode ser eliminada porque os dados reais têm aleatoriedade inerente. Mesmo o modelo perfeito teria erro nesses dados porque há fatores que não estão nos dados (ex: o preço de um imóvel pode depender de se o proprietário está com pressa para vender, algo que não está nos dados).
</div>

<div class="explicacao">
<sup>68</sup> *Viés vs Variância em palavras simples*
- **Viés alto** = modelo muito simplista (ex: tentar prever preço de imóvel usando só o número de quartos). Resultado: erra tanto no treino quanto no teste.
- **Variância alta** = modelo muito complexo que decorou os dados (ex: memorizou endereços exatos de casas do treino). Resultado: acerta tudo no treino, erra tudo no teste.
</div>

**Tabela 7 — Regimes de viés e variância**

| Regime | Viés | Variância | Diagnóstico | O que fazer |
|--------|------|-----------|-------------|-------------|
| **Underfitting**<sup>69</sup> | Alto | Baixo | Acurácia baixa no treino e no teste | Mais capacidade, mais features, menos regularização, treinar mais |
| **Overfitting**<sup>70</sup> | Baixo | Alto | Acurácia alta no treino, baixa no teste | Mais dados, regularização (WD, dropout), early stopping, modelo menor |
| **Sweet Spot** | Balanceado | Balanceado | Treino ≈ Val ≈ Test | ✅ Pronto para deploy |

<div class="explicacao">
<sup>69</sup> *O que é Underfitting (Subajuste)?*
É quando o modelo é muito simples e não aprende nem os dados de treino. Tanto a acurácia de treino quanto a de validação ficam baixas. A solução é usar um modelo mais complexo, adicionar mais features ou reduzir a regularização.
</div>

<div class="explicacao">
<sup>70</sup> *O que é Overfitting (Superajuste)?*
É quando o modelo decora os dados de treino e falha em dados novos. A acurácia de treino fica alta, mas a de validação fica baixa. A solução é adicionar mais dados, usar regularização (dropout, weight decay), usar early stopping (parar o treino antes de decorar) ou usar um modelo menor.
</div>

> ⚠️ **Erro Comum**: "Meu modelo tem 99% de acurácia no treino e 60% no teste — vou treinar mais épocas."
> ✅ **Correção**: Isso é **overfitting**. Treinar mais piora a situação. Adicione regularização ou mais dados.

### 1.5.2 Curvas de Aprendizado (Learning Curves)

Curvas de aprendizado são gráficos que mostram como a acurácia (ou outra métrica) muda à medida que você dá mais dados de treino para o modelo.

**Tabela 8 — Interpretação de curvas de aprendizado**

| Regime | Treino | Validação | Gap | Interpretação |
|--------|--------|-----------|-----|---------------|
| **Underfitting** | Baixa | Baixa | Pequeno | Modelo muito simples / poucas features / regularização excessiva |
| **Overfitting** | Alta | Baixa | Grande | Modelo memoriza treino / poucos dados / regularização insuficiente |
| **Good Fit** | Alta | Alta | Pequeno | Generalização saudável — pronto para deploy |

**Como plotar no seu projeto (funciona em servidores sem interface gráfica):**

```python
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
```

---

## 1.6 Métricas: O Que Otimizamos, O Que Reportamos

Métricas são ferramentas de medição. Elas dizem se o modelo está acertando ou errando, e por quanto. Não existe uma métrica perfeita para tudo — a escolha depende do problema.

### 1.6.1 Classificação

**Tabela 9 — Métricas de classificação**

| Métrica | O que mede, em palavras simples | Quando usar |
|---------|---------------------------------|-------------|
| **Accuracy**<sup>71</sup> | Porcentagem de acertos totais | Classes balanceadas, baseline simples |
| **Precision**<sup>72</sup> | De todos os que o modelo disse "positivo", quantos realmente são | Custo de falso positivo alto (ex: marcar e-mail legítimo como spam) |
| **Recall**<sup>73</sup> | De todos os que são realmente "positivos", quantos o modelo encontrou | Custo de falso negativo alto (ex: não detectar câncer) |
| **F1-score**<sup>74</sup> | Média harmônica entre Precision e Recall | Classes desbalanceadas, trade-off entre precisão e recall |
| **AUC-ROC**<sup>75</sup> | Área sob a curva que compara taxa de acertos vs. taxa de falsos alarmes | Ranking, quando não queremos fixar um limite (threshold) |
| **AUC-PR**<sup>76</sup> | Área sob a curva Precision vs. Recall | **Classes muito desbalanceadas** |
| **Matthews Corr. (MCC)**<sup>77</sup> | Mede a qualidade geral da classificação, equilibrada | Balanceada mesmo com desbalanceamento |

<div class="explicacao">
<sup>71</sup> *O que é Accuracy (Acurácia)?*
É a fração de previsões corretas entre todas as previsões feitas. Se o modelo fez 100 previsões e acertou 85, a acurácia é 85%. Funciona bem quando as classes estão balanceadas (quantidade similar de exemplos de cada classe).
</div>

<div class="explicacao">
<sup>72</sup> *O que é Precision (Precisão)?*
De todos os exemplos que o modelo classificou como positivos, quantos são realmente positivos. Exemplo: se o modelo marcou 10 e-mails como spam, e 8 realmente eram spam, a precisão é 80%. Importante quando o custo de um falso positivo é alto (marcar um e-mail importante como spam).
</div>

<div class="explicacao">
<sup>73</sup> *O que é Recall (Sensibilidade)?*
De todos os exemplos que são realmente positivos, quantos o modelo conseguiu identificar. Exemplo: se existem 10 e-mails de spam na caixa de entrada e o modelo encontrou 7, o recall é 70%. Importante quando o custo de um falso negativo é alto (não detectar um câncer).
</div>

<div class="explicacao">
<sup>74</sup> *O que é F1-score?*
É a média harmônica entre precisão e recall. Útil quando há desbalanceamento de classes e você quer equilibrar os dois. Se a precisão é 0,8 e o recall é 0,6, o F1-score é cerca de 0,68.
</div>

<div class="explicacao">
<sup>75</sup> *O que é AUC-ROC?*
Área sob a curva Característica de Operação do Receptor. Mede a capacidade do modelo de separar classes positivas de negativas em diferentes limites de decisão. Valor de 1,0 é perfeito; 0,5 é equivalente a chutar aleatoriamente.
</div>

<div class="explicacao">
<sup>76</sup> *O que é AUC-PR?*
Área sob a curva Precisão-Recall. É mais informativo que AUC-ROC quando as classes são muito desbalanceadas (ex: 1% de fraudes, 99% de transações legítimas).
</div>

<div class="explicacao">
<sup>77</sup> *O que é MCC (Coeficiente de Correlação de Matthews)?*
É uma métrica equilibrada que leva em conta todos os quatro quadrantes da matriz de confusão (Verdadeiros Positivos, Verdadeiros Negativos, Falsos Positivos, Falsos Negativos). Funciona bem mesmo quando as classes estão muito desbalanceadas.
</div>

> 💡 **Na Prática**: Para **multi-classe** (mais de duas classes), use `macro` (média que trata todas as classes igualmente) ou `weighted` (média ponderada pelo número de exemplos de cada classe). **Evite `micro` em multi-classe desbalanceado** — ele equivale a accuracy e esconde o desempenho em classes minoritárias. Em multi-label, micro-F1 ≠ accuracy.

### 1.6.2 Geração de Texto / LLMs

**Tabela 10 — Métricas para geração de texto / LLMs**

| Métrica | O que mede | Limitação |
|---------|------------|-----------|
| **Perplexity**<sup>78</sup> | Quão "surpreso" o modelo fica com um texto | Correlaciona mal com qualidade avaliada por humanos |
| **BLEU / ROUGE**<sup>79</sup> | Sobreposição de n-gramas com um texto de referência | Não captura semântica, penaliza variações válidas |
| **BERTScore**<sup>80</sup> | Similaridade de embeddings contextuais | Melhor, mas ainda é um proxy |
| **LLM-as-Judge**<sup>81</sup> | Um modelo maior (GPT-4, Claude) avalia a saída | Viés de posição, custo, não determinístico |
| **Benchmarks**<sup>82</sup> | Testes padronizados (MMLU, GPQA, MATH, HumanEval, SWE-bench) | Satram rápido, risco de contaminação de treino |

<div class="explicacao">
<sup>78</sup> *O que é Perplexity (Perplexidade)?*
É uma medida de quão bem um modelo de linguagem prevê uma amostra de texto. Quanto menor a perplexidade, melhor o modelo está prevendo o texto. Pode ser pensado como "quantas palavras o modelo está considerando como próxima palavra possível" — menor número significa que o modelo está mais confiante em sua previsão.
</div>

<div class="explicacao">
<sup>79</sup> *O que são BLEU / ROUGE?*
São métricas de sobreposição de n-gramas usados para avaliar tradução automática (BLEU) e resumo de texto (ROUGE). Comparam o texto gerado pelo modelo com um texto de referência escrito por um humano. A limitação é que não capturam semântica: uma frase perfeitamente correta mas com palavras diferentes da referência recebe nota baixa.
</div>

<div class="explicacao">
<sup>80</sup> *O que é BERTScore?*
É uma métrica que usa embeddings do BERT para medir similaridade semântica entre um texto gerado e uma referência. É melhor que BLEU/ROUGE porque entende o significado, não apenas se as palavras coincidem, mas ainda é um proxy (não é uma avaliação humana real).
</div>

<div class="explicacao">
<sup>81</sup> *O que é LLM-as-Judge?*
É um método de avaliação em que um modelo de linguagem grande (ex: GPT-4, Claude) julga a qualidade da saída de outro modelo. É mais flexível que métricas automáticas, mas tem limitações: viés de posição (preferir a primeira ou segunda opção apresentada), custo financeiro e não é determinístico (pode dar notas diferentes para a mesma resposta em momentos diferentes).
</div>

<div class="explicacao">
<sup>82</sup> *O que são Benchmarks?*
São conjuntos de dados e tarefas padronizados usados para comparar modelos de forma justa. Exemplos: MMLU (conhecimento geral), GPQA (perguntas de nível de pós-graduação em ciências), MATH (matemática), HumanEval (programação), SWE-bench (engenharia de software). A limitação é que eles saturam rápido (modelos ficam tão bons que o benchmark não diferencia mais) e há risco de contaminação de treino (o modelo pode ter visto as questões durante o treinamento).
</div>

---

## 1.7 Classificando Problemas Reais: Exercício Prático

> 🎯 **Atividade**: Para cada cenário abaixo, identifique: (a) Tipo de aprendizado, (b) Entrada e Saída, (c) Métrica principal, (d) Baseline simples.

**Tabela 11 — Classificação de problemas reais**

| Cenário | Tipo | $X$ | $Y$ | Métrica | Baseline |
|---------|------|-----|-----|---------|----------|
| Prever churn de clientes | Supervisionado (classificação) | Features tabulares | Binário (churn/sim) | AUC-PR, F1 | Regressão logística + features eng. |
| Segmentar clientes por comportamento | Não-supervisionado (clustering) | Histórico de compras | Clusters (latente) | Silhouette, análise qualitativa | K-means + PCA |
| Traduzir PT → EN | Supervisionado (seq2seq) | Texto PT | Texto EN | BLEU, COMET, BERTScore | Transformers pré-treinado (mBART) |
| Agente que joga Mario | RL | Frame + estado | Ações (botões) | Score, nível alcançado | PPO + CNN |
| Gerar código a partir de docstring | Auto-supervisionado (gen) | Docstring + contexto | Código | Pass@k, HumanEval | CodeLlama / StarCoder fine-tuned |
| Detectar defeito em peça industrial | Supervisionado (classificação/segmentação) | Imagem | Binário / Mapa de calor | F1, IoU (segmentação) | ResNet + Focal Loss / U-Net |

---

## 1.8 Projeto Integrador: "Classificador de Intenção de Texto — Do Zero ao Deploy"

> 🎯 **Objetivo**: Aplicar todo o pipeline do Cap. 1 em um problema realista de NLP.

### Dataset: **Banking77** (77 intenções bancárias, 13.083 amostras)

- **Fonte**: `datasets` (Hugging Face) — `PolyAI/banking77`
- **Tarefa**: Classificação multi-classe (77 classes)
- **Split oficial**: Train 9.003 / Val 1.000 / Test 1.000 (total 13.083)

### Entregáveis (pasta `chapter-01-intro/project/`):

```text
project/
+-- config.yaml              # Hiperparâmetros, paths, seeds
+-- data/
|   +-- download.py          # Baixa e salva splits estratificados
|   +-- explore.ipynb        # EDA: distribuição classes, comprimento, idiomas
+-- features/
|   +-- text_preprocessing.py # Limpeza, tokenização, vocabulary
+-- models/
|   +-- baseline_tfidf.py    # TF-IDF + LogisticRegression (scikit-learn)
|   +-- baseline_mlp.py      # MLP em embeddings pré-treinados (sentence-transformers)
|   +-- baseline_llm.py      # Few-shot com GPT-4o-mini / Llama-3.1-8B
+-- train.py                 # Loop único: python train.py --model tfidf
+-- eval.py                  # Métricas + matriz confusão + error analysis
+-- serve.py                 # FastAPI / Gradio demo
+-- Dockerfile               # Container reprodutível
+-- requirements.txt         # Dependências pinadas
+-- .github/workflows/ci.yml # Testes + lint + treino smoke
+-- README.md                # Como rodar, resultados, decisões
```

### Critérios de Sucesso:

**Tabela 12 — Critérios de sucesso do projeto integrador**

| Modelo | Val Acc (target) | Test Acc | Latência (CPU) | Tamanho |
|--------|------------------|----------|----------------|---------|
| TF-IDF + LR | ≥ 88% | ≥ 87% | < 10ms | ~5 MB |
| MLP + SBERT | ≥ 93% | ≥ 92% | < 50ms | ~50 MB |
| LLM Few-shot | ≥ 90% | ≥ 89% | ~500ms (API) | N/A |

> 💡 **Na Prática**: O baseline TF-IDF + LR **muitas vezes vence** deep learning em dados tabulares/texto curto com poucas amostras. **Sempre comece pelo baseline simples.**

---

## 1.9 Exercícios

### 🟢 Nível Conceitual

1. **Definições**: Explique a diferença entre "IA", "ML", "DL" e "IA Generativa" para um CEO não-técnico (máx. 3 frases cada).
2. **Taxonomia**: Classifique: (a) Detecção de fraude em cartão, (b) Agrupamento de notícias por tópico, (c) AlphaGo, (d) BERT, (e) GPT-4, (f) Sistema de recomendação Netflix.
3. **Viés-Variância**: Desenhe curvas de aprendizado para: (a) Modelo linear em dados não-lineares, (b) Rede profunda sem regularização em dataset pequeno, (c) Modelo bem regularizado.

### 🟡 Nível Implementação

4. **Pipeline**: Implemente `download.py` para Banking77 com split estratificado e salvamento em Parquet.
5. **Baseline**: Treine TF-IDF + LogisticRegression com `sklearn`. Logue métricas (acc, F1-macro, AUC-ROC) no MLflow.
6. **Error Analysis**: No `eval.py`, mostre top-10 classes mais confundidas (matriz de confusão) + 5 exemplos por classe.

### 🔴 Nível Pesquisa/Open-ended

7. **Scaling Law Mini**: Treine MLP + SBERT variando tamanho do treino (10%, 25%, 50%, 100%). Plote acc vs log(train_size). Extrapola: quantos dados para 95%?
8. **LLM vs SLM**: Compare few-shot GPT-4o-mini vs fine-tuned Llama-3.1-8B (QLoRA) no Banking77. Custo, latência, qualidade.
9. **Active Learning**: Implemente loop: modelo → incerteza (entropy) → humano rotula 50 amostras → retreina. Quantas iterações para atingir 93%?

---

## 1.10 Referências & Leitura Adicional

**Tabela 13 — Referências essenciais**

| Tópico | Referência Essencial |
|--------|----------------------|
| História da IA | Russell & Norvig, *Artificial Intelligence: A Modern Approach* (4th ed.) — Cap. 1 |
| Taxonomia de ML | Pedro Domingos, *The Master Algorithm* (2015) — "Cinco tribos do ML" |
| Scaling Laws | Kaplan et al. (2020) "Scaling Laws for Neural Language Models" |
| RLHF | Ouyang et al. (2022) "Training language models to follow instructions with human feedback" (InstructGPT) |
| Avaliação LLMs | Chang et al. (2024) "A Survey on Evaluation of Large Language Models" |
| Boas práticas ML | Google, *Rules of ML: Best Practices for ML Engineering* (2020) |
| MLOps | Valliappa Lakshmanan, *Machine Learning Engineering in Action* (Manning, 2023) |

---

## Caixas de Resumo do Capítulo

> ✅ **O que você deve saber ao terminar este capítulo:**
> 1. Distinguir IA / ML / DL / IA Generativa e saber quando cada um se aplica
> 2. Classificar qualquer problema em: supervisionado / não-supervisionado / RL / auto-supervisionado
> 3. Desenhar o pipeline universal de ML: dados → features → modelo → treino → eval → deploy
> 4. Diagnosticar underfitting vs overfitting via curvas de aprendizado e trade-off viés-variância
> 5. Escolher métrica apropriada: Accuracy/F1/AUC-PR (classif), Perplexity/BLEU/LLM-judge (gen)
> 6. Entregar baseline simples (TF-IDF + LR) versionado, testado, com error analysis

> 🎒 **Próximo capítulo (Cap. 2):** *Matemática Essencial para IA* — Álgebra linear, cálculo, probabilidade, otimização. **Não é "matemática para matemáticos" — é a matemática que você *usa* para debugar gradientes, escolher inicialização, entender attention, e não treinar NaN.**

---

*Fim do Capítulo 1. Código completo no repositório do livro: `https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm/tree/main/chapter-01-intro/`*