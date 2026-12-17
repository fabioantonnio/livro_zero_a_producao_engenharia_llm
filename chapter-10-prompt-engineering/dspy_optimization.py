"""
DSPy (Khattab et al., 2023): Programação declarativa + otimização automática
Nota: DSPy API evolui rapidamente - verifique docs atuais em github.com/stanfordnlp/dspy
"""

# pip install dspy-ai
import dspy
from dspy import Signature, InputField, OutputField, Module, ChainOfThought
from dspy.teleprompt import BootstrapFewShotWithRandomSearch, MIPROv2

# ---------------------------------------------------------
# 1. DEFINIR SIGNATURE (Contrato I/O)
# ---------------------------------------------------------
class QASignature(Signature):
    """Question answering com citações"""
    context: str = InputField(desc="Retrieved context passages")
    question: str = InputField(desc="User question")
    answer: str = OutputField(desc="Answer with [Source X] citations")
    confidence: float = OutputField(desc="Confidence 0-1")

class MathSignature(Signature):
    """Math problem solving"""
    problem: str = InputField()
    reasoning: str = OutputField(desc="Step-by-step reasoning")
    answer: str = OutputField(desc="Final answer")

# ---------------------------------------------------------
# 2. MÓDULOS DSPY
# ---------------------------------------------------------
class QAModule(Module):
    def __init__(self):
        super().__init__()
        self.qa = ChainOfThought(QASignature)
    
    def forward(self, context, question):
        return self.qa(context=context, question=question)

class MathModule(Module):
    def __init__(self):
        super().__init__()
        self.solve = ChainOfThought(MathSignature)
    
    def forward(self, problem):
        return self.solve(problem=problem)

# ---------------------------------------------------------
# 3. OTIMIZAÇÃO COM BOOTSTRAPFEWSHOTWITHRANDOMSEARCH (DSPy 2.4+)
# ---------------------------------------------------------
def optimize_with_dspy():
    # Configurar LLM
    turbo = dspy.LM('openai/gpt-4o-mini', max_tokens=1000)
    dspy.settings.configure(lm=turbo)
    
    # Dataset de treino (exemplos)
    trainset = [
        dspy.Example(
            context="Paris is the capital of France. Population: 2.1M.",
            question="What is the capital of France?",
            answer="Paris [Source 1]",
            confidence=0.99
        ).with_inputs('context', 'question'),
        # ... mais exemplos
    ]
    
    # Módulo base
    qa = QAModule()
    
    # Otimizador: BootstrapFewShotWithRandomSearch (substitui BootstrapFewShot)
    optimizer = BootstrapFewShotWithRandomSearch(
        metric=qa_metric,  # Função de avaliação
        max_bootstrapped_demos=8,
        max_labeled_demos=4,
    )
    
    compiled_qa = optimizer.compile(qa, trainset=trainset)
    
    # Uso
    result = compiled_qa(
        context="Berlin is capital of Germany. Population: 3.7M.",
        question="What is the capital of Germany?"
    )
    print(result.answer)
    
    return compiled_qa

def qa_metric(gold, pred, trace=None):
    """Métrica para otimização: accuracy + citation quality"""
    # Verificar se resposta contém informação correta
    # Simplificado: verificar se resposta esperada está contida
    return gold.answer.lower() in pred.answer.lower()

# ---------------------------------------------------------
# 4. MIPROv2 (Otimizador Avançado - instruções + demos) - DSPy 2.4+
# ---------------------------------------------------------
def optimize_with_mipro(trainset):
    optimizer = MIPROv2(
        metric=qa_metric,
        num_candidates=10,
        init_temperature=1.0,
        verbose=True,
    )
    
    compiled = optimizer.compile(QAModule(), trainset=trainset)
    return compiled
