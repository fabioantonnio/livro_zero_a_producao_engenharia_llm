"""
Structured Output para modelos locais (vLLM, TGI, llama.cpp)
"""

# Instructor (patch OpenAI client para structured output)
# pip install instructor
try:
    import instructor
    from openai import OpenAI
    client = instructor.from_openai(OpenAI(base_url="http://localhost:8000/v1", api_key="dummy"))
except ImportError:
    client = None
    print("instructor não instalado. Instale com: pip install instructor")

class Answer(BaseModel):
    answer: str
    confidence: float
    citations: List[str]

# Uso transparente
response = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "What is attention?"}],
    response_model=Answer,
    temperature=0,
)

# ---------------------------------------------------------
# OUTLINES (Constrained Decoding)
# pip install outlines
try:
    import outlines
    from outlines.models import Transformers

    model = outlines.models.Transformers("meta-llama/Meta-Llama-3.1-8B-Instruct")

    # JSON Schema constrained generation
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["answer", "confidence"],
    }

    generator = outlines.generate.json(model, schema)
    result = generator("What is the capital of France?")
    print(result)  # Garantido ser JSON válido conforme schema

    # Regex constrained generation
    regex_generator = outlines.generate.regex(model, r"\d{4}-\d{2}-\d{2}")
    date = regex_generator("Today's date is:")
except ImportError:
    print("outlines não instalado. Instale com: pip install outlines")
