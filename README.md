# Do Zero à Produção: Engenharia de LLMs

Uma jornada de 20 capítulos do conceito à produção enterprise.

[![GitHub](https://img.shields.io/badge/GitHub-fabioantonnio/livro_zero_a_producao_engenharia_llm-blue?logo=github)](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Português](https://img.shields.io/badge/idioma-Português-brightgreen)](README.md)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm/pulls)

---

## 📖 Sobre o Livro

**Do Zero à Produção: Engenharia de LLMs** é um guia progressivo que leva o leitor dos fundamentos matemáticos da inteligência artificial até a engenharia de produção de grandes modelos de linguagem (LLMs) em escala enterprise — com **código executável em cada capítulo**.

Este livro nasceu de uma necessidade prática: **não encontrei um único recurso que conectasse os fundamentos matemáticos à engenharia de produção de LLMs em escala enterprise, com código executável em cada capítulo**.

Durante a jornada rumo aos LLMs, foi preciso costurar conhecimentos dispersos:
- Livros teóricos que ignoram a prática de produção
- Tutoriais práticos que ignoram a matemática por trás
- Papers acadêmicos desconectados da realidade de deploy
- Documentações de ferramentas que assumem conhecimento prévio extensivo

Este livro é **o recurso que eu gostaria de ter tido** quando comecei. Ele foi escrito para ser **a ponte** entre:
- O conceito e a implementação
- A teoria e o código que roda em produção
- O "como fazer" e o "por que funciona"
- O protótipo no notebook e o sistema em produção com 10k req/s

> "A melhor maneira de prever o futuro é inventá-lo." — Alan Kay  
> Este livro é meu convite para você inventar o seu.

---

## 👤 Sobre o Autor

**Fábio**  
Jaú, SP — 2026

Engenharia da Computação (cursando, conclusão prevista 2029) | Pós-graduação em Segurança da Informação | Graduação em Gestão da Tecnologia da Informação (2017)

Ex-técnico de informática, apaixonado por tecnologia desde os tempos do 486 DX2-66 com 8 MB de RAM. Aos 43 anos, a animação diante de um novo paper de IA, de uma arquitetura inovadora ou de um benchmark surpreendente é idêntica à do garoto que digitava seus primeiros `PRINT "HELLO WORLD"` em BASIC.

- GitHub: [fabioantonnio](https://github.com/fabioantonnio)
- Repositório: [livro_zero_a_producao_engenharia_llm](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm)

---

## 📑 Estrutura do Livro (20 Capítulos)

O livro está organizado em 4 partes, de forma progressiva: **Conceitos → Prática → Criação de Modelos & Ferramentas → Produção**.

---

### Parte 1: Fundamentos — A Base Conceitual (Capítulos 1–4)

#### Cap. 1: O que é Inteligência Artificial?
- História breve: de Turing aos LLMs
- IA Simbólica vs. Aprendizado de Máquina vs. Deep Learning
- Tipos de aprendizado: supervisionado, não-supervisionado, reforço, auto-supervisionado
- **Prática**: Classificar problemas reais em categorias de ML

#### Cap. 2: Matemática Essencial para IA (sem medo)
- Álgebra linear: vetores, matrizes, multiplicação, autovalores
- Cálculo: derivadas, gradientes, chain rule, backpropagation intuitivo
- Probabilidade & Estatística: distribuições, Bayes, entropia, KL-divergence
- Otimização: GD, SGD, Adam, learning rate, scheduling
- **Prática**: Implementar forward/backward pass manual em NumPy

#### Cap. 3: Redes Neurais — Do Perceptron ao MLP
- Neurônio artificial, funções de ativação (ReLU, GELU, Swish, etc.)
- Arquitetura: camadas, pesos, bias, forward pass
- Funções de perda: MSE, Cross-Entropy, Contrastive, etc.
- Backpropagation passo a passo
- **Prática**: Treinar MLP no MNIST do zero (PyTorch + NumPy puro)

#### Cap. 4: O Ecossistema Moderno de Ferramentas
- Python: NumPy, Pandas, Matplotlib/Seaborn
- Frameworks: PyTorch (foco), TensorFlow/Keras, JAX
- Experiment tracking: Weights & Biases, MLflow, TensorBoard
- Versionamento de dados: DVC, LakeFS
- Ambientes: Docker, Conda, Poetry, UV
- **Prática**: Setup completo de projeto reprodutível + experiment tracking

---

### Parte 2: Arquiteturas Fundamentais (Capítulos 5–9)

#### Cap. 5: CNNs — Visão Computacional Clássica
- Convolução, pooling, receptive field, stride, padding
- Arquiteturas históricas: LeNet, AlexNet, VGG, ResNet, EfficientNet
- Transfer learning, fine-tuning, feature extraction
- Detecção: YOLO, Faster R-CNN, DETR
- Segmentação: U-Net, Mask R-CNN, SAM
- **Prática**: Treinar classificador + detector + segmentador customizados

#### Cap. 6: RNNs, LSTMs, GRUs — Sequências e Tempo
- Problema do gradiente vanishing/exploding
- LSTM/GRU: gates, cell state, hidden state
- Bidirecional, attention aditiva (Bahdanau)
- **Prática**: Language model character-level + seq2seq translation

#### Cap. 7: Attention & Transformers — A Revolução
- Self-attention: Q, K, V, scores, softmax, multi-head
- Positional encoding: absoluto, relativo, RoPE, ALiBi
- Encoder-Decoder: BERT (encoder-only), GPT (decoder-only), T5 (enc-dec)
- Escalabilidade: FlashAttention, KV-cache, Grouped-Query Attention
- **Prática**: Implementar Transformer do zero (minGPT/minBERT) + treinar pequeno LM

#### Cap. 8: Embeddings & Representação
- Word2Vec, GloVe, FastText (contexto histórico)
- Embeddings contextuais: BERT, E5, BGE, OpenAI embeddings
- Similaridade: cosseno, dot product, ANN (FAISS, HNSW, ScaNN)
- **Prática**: Sistema de busca semântica + RAG básico

#### Cap. 9: Arquiteturas Modernas SOTA (2023–2025)
- Mixture of Experts (MoE): Switch Transformers, DeepSeekMoE
- State Space Models: Mamba, Jamba, RWKV
- Multimodal: CLIP, Flamingo, LLaVA, GPT-4V, Gemini
- Reasoning: Chain-of-Thought, Tree-of-Thought, Self-Consistency, ReAct
- **Prática**: Fine-tuning LoRA/QLoRA em modelo aberto (Llama/Qwen/Gemma)

---

### Parte 3: Engenharia de Prompts, RAG & Agents (Capítulos 10–14)

#### Cap. 10: Prompt Engineering Profundo
- Princípios: clareza, contexto, exemplos (few-shot), CoT
- Técnicas avançadas: Self-Consistency, Tree-of-Thought, Graph-of-Thought
- Prompt optimization: DSPy, OPRO, APE, prompt tuning (soft prompts)
- Evaluation: LLM-as-judge, benchmarks (MMLU, GSM8K, HumanEval, MT-Bench)
- **Prática**: Pipeline de otimização de prompts com DSPy

#### Cap. 11: RAG — Retrieval-Augmented Generation
- Indexação: chunking strategies, embeddings, metadata
- Retrieval: dense (ANN), sparse (BM25), hybrid, reranking (cross-encoder)
- Geração: citation, grounding, hallucination reduction
- Advanced: GraphRAG, Self-RAG, Corrective RAG, Agentic RAG
- **Prática**: RAG production-ready com LangChain/LlamaIndex + avaliação

#### Cap. 12: Agents & Tool Use
- Arquitetura de agente: planning, memory, tools, reflection
- Frameworks: LangGraph, AutoGen, CrewAI, OpenAI Assistants, PydanticAI
- Patterns: ReAct, Plan-and-Execute, Reflexion, Self-Ask
- Multi-agent: debate, collaboration, hierarchical
- **Prática**: Agente autônomo de pesquisa/coding com ferramentas customizadas

#### Cap. 13: Function Calling, Structured Output & Tools
- Function calling nativo: OpenAI, Anthropic, Gemini, modelos locais
- Structured output: JSON Schema, Pydantic, Instructor, outlines
- Tool design: API wrappers, sandboxing, security, observability
- **Prática**: Biblioteca de tools reutilizáveis + registry + eval

#### Cap. 14: Evaluation, Guardrails & Observabilidade
- Métricas: perplexity, BLEU/ROUGE, BERTScore, LLM-as-judge
- Benchmarks: MMLU, GPQA, MATH, HumanEval, SWE-bench, LiveBench
- Guardrails: NeMo Guardrails, Guardrails AI, LangChain output parsers
- Observabilidade: tracing (LangSmith, Arize, Phoenix), logging, alertas
- **Prática**: Pipeline de eval contínuo + dashboard de monitoramento

---

### Parte 4: Treinamento & Criação de Modelos (Capítulos 15–20)

#### Cap. 15: Pré-treinamento de LLMs — Do Zero
- Data: fontes (Common Crawl, The Pile, FineWeb), filtragem, deduplicação, tokenização (BPE, Unigram, Byte-level)
- Scaling Laws: Chinchilla, Kaplan, muP, data-constrained vs compute-constrained
- Arquitetura: decisões de design (depth vs width, attention variant, normalization)
- Distributed training: Data Parallel (DDP), Tensor Parallel, Pipeline Parallel, Sequence Parallel, ZeRO (DeepSpeed, Megatron-LM)
- Mixed precision: FP16, BF16, FP8, quantization-aware training
- **Prática**: Pré-treinar modelo 100M–1B em cluster multi-GPU (script completo)

#### Cap. 16: Pós-treinamento — SFT, RLHF, DPO & Alinhamento
- Supervised Fine-Tuning (SFT): chat templates, instruction tuning, data quality
- Reward Modeling: training RM, preference data, labeling
- RLHF: PPO, GRPO, challenges (reward hacking, KL collapse)
- Direct Preference Optimization (DPO), IPO, KTO, SimPO — sem RL
- Constitutional AI, RLAIF, Self-Rewarding LMs
- **Prática**: Pipeline SFT → DPO em modelo 7B (QLoRA + TRL)

#### Cap. 17: Fine-tuning Eficiente (PEFT)
- LoRA/QLoRA: rank, alpha, dropout, target modules, merging
- Adapters, Prefix/Prompt Tuning, IA³, VeRA, DoRA, LoRA+
- Composition: multi-adapter, adapter fusion, merging strategies (TIES, DARE, SLERP)
- **Prática**: Benchmark comparativo de métodos PEFT em tarefas downstream

#### Cap. 18: Quantização & Compressão para Deploy
- PTQ: GPTQ, AWQ, GGUF, HQQ, QuaRot, SpinQuant
- QAT: quantization-aware training, LSQ, learned scaling
- Pruning: magnitude, Wanda, SparseGPT, structured pruning
- Distillation: logit-based, feature-based, progressive
- **Prática**: Quantizar modelo 70B → 4-bit/8-bit + avaliar qualidade/latência

#### Cap. 19: Inferência Otimizada & Serving
- KV Cache: paging (vLLM), prefix caching, chunked prefill
- Batching: continuous batching, iteration-level scheduling
- Speculative decoding: Medusa, EAGLE, Lookahead, draft models
- Engines: vLLM, TGI, SGLang, TensorRT-LLM, llama.cpp, Ollama
- Benchmarking: throughput, latency (TTFT, TPOT), concurrency
- **Prática**: Deploy de modelo quantizado com vLLM/TGI + load test

#### Cap. 20: MLOps para LLMs — Produção Real
- CI/CD para ML: testes de modelo, data validation, model registry
- Feature stores, prompt versioning, dataset versioning
- Canary deploy, A/B testing, shadow mode
- Cost optimization: GPU sharing, spot instances, auto-scaling
- Segurança: PII detection, prompt injection defense, output filtering
- **Prática**: Pipeline MLOps end-to-end (GitHub Actions + Kubernetes/KServe)

---

## 📎 Apêndices

| Apêndice | Conteúdo |
|----------|----------|
| A | Cheatsheet: PyTorch, NumPy, Einops, FlashAttention |
| B | Configs de treinamento: YAMLs para 1B, 7B, 70B (DeepSpeed, FSDP, Megatron) |
| C | Checklists: Data Quality, Model Evaluation, Production Readiness, Safety |
| D | Glossário técnico bilíngue (PT/EN) |
| E | Recursos curados: papers, blogs, cursos, repos, newsletters, conferências |
| F | Templates: PRD de feature IA, Model Card, Incident Report, Runbook |

---

## 🎓 Características Pedagógicas

Em **cada capítulo** você encontra:

| Elemento | Descrição |
|----------|-----------|
| 📝 **Conceito-chave** | Resumo em 1 frase no início |
| 👁️ **Intuição visual** | Diagramas ASCII/mermaid + referências a visualizações interativas |
| 💻 **Código comentado** | Snippets essenciais no texto; repos completos no GitHub |
| ⚠️ **Erro Comum** | Armadilhas frequentes e como evitar (baseadas em cicatrizes reais) |
| 🏭 **Na Prática** | Decisões de engenharia reais (ex: "Por que BF16 e não FP16 em H100?") |
| 🧪 **Exercícios** | 3 níveis — 🟢 Conceitual, 🟡 Implementação, 🔴 Pesquisa/Open-ended |
| 📦 **Projeto integrador** | Ao final de cada Parte, projeto que consolida tudo |

---

## 📁 Estrutura do Repositório Companheiro

```text
/chapter-03-mlp/           # Código do Cap. 3
/chapter-07-transformer/   # minGPT implementado
/chapter-15-pretrain/      # Scripts de pré-treinamento distribuído
/chapter-16-rlhf/          # Pipeline SFT→DPO
/chapter-19-serving/       # Dockerfiles, helm charts, load tests
/projects/                 # Projetos integradores por Parte
/templates/                # Templates reutilizáveis
/benchmarks/               # Scripts de eval padronizados
```

---

## 🎯 Para Quem É Este Livro

Este livro é para **você** que:

- **Vem da prática** (suporte, desenvolvimento, infra) e quer entender a matemática por trás da mágica
- **Vem da teoria** (matemática, física, ciência da computação) e quer ver o código rodando em produção
- **É autodidata** por natureza e aprende melhor construindo do que lendo
- **Quer ir além do "hello world"** e construir sistemas de IA confiáveis, observáveis, seguros e escaláveis
- **Acredita que entender o "por que" é pré-requisito para o "como" bem feito**

### Como ler (sugestão por perfil)

| Perfil | Sugestão |
|--------|----------|
| **Desenvolvedor/Engenheiro** | Capítulos 1-4 → 7 (Transformers do zero) → 15-20 (treinamento, serving, MLOps) |
| **Cientista de Dados/ML Engineer** | Capítulos 3-4 (base) → 5-9 (arquiteturas) → 10-14 (engenharia LLMs) → 15-18 (treinamento/compressão) |
| **Arquiteto/Tech Lead** | Capítulos 1, 4, 14, 19, 20 (visão sistêmica, serving, MLOps, governança) |
| **Estudante/Autodidata** | **Sequencial** (1 a 20) — cada capítulo constrói sobre o anterior |
| **Pesquisador** | Capítulos 7, 15, 16, 17, 18 (fronteiras: Transformers, pré-treino, alinhamento, PEFT, compressão) |

---

## ⭐ Diferenciais deste Livro

1. **Progressão real**: não pula do "olá mundo" para "treine seu GPT" — cada passo constrói o anterior
2. **Código production-grade**: não é "tutorial toy" — usa padrões de indústria (config-driven, tipado, testado)
3. **Decisões explicadas**: "por que isso?" não apenas "como fazer"
4. **Avaliação rigorosa**: ensina *como medir* se algo funciona, não apenas como construir
5. **Atualizável**: estrutura modular permite adicionar capítulos sobre novidades
6. **Bilíngue técnico**: termos em EN + explicação em PT — prepara para literatura global

---

## 🚀 Como Contribuir

Contribuições são bem-vindas! Se você quiser ajudar com revisão, correções, novos exemplos ou sugestões:

1. Faça um fork deste repositório
2. Crie uma branch com sua feature (`git checkout -b feature/minha-melhoria`)
3. Commit suas alterações (`git commit -m 'feat: adiciona melhoria X'`)
4. Faça push para a branch (`git push origin feature/minha-melhoria`)
5. Abra um Pull Request

---

## 📄 Licença

Este projeto está licenciado sob a Licença MIT — veja o arquivo [LICENSE](LICENSE) para mais detalhes.

---

## 🔗 Links Úteis

- [Repositório no GitHub](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm)
- [Issues](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm/issues)
- [Pull Requests](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm/pulls)
- [Discussões](https://github.com/fabioantonnio/livro_zero_a_producao_engenharia_llm/discussions)

---

*Este README faz parte do livro **"Do Zero à Produção: Engenharia de LLMs — uma jornada de 20 capítulos do conceito à produção enterprise"**.*

Desenvolvido por [Fábio](https://github.com/fabioantonnio) — Jaú, SP, 2026.
