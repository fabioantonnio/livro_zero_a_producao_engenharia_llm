"""
Function Calling nativo + Structured Output
"""

from typing import List, Dict, Any
from pydantic import BaseModel, Field
from openai import OpenAI
import json
import sys
import subprocess
import tempfile
import os

client = OpenAI()

# ---------------------------------------------------------
# PYDANTIC MODELS PARA STRUCTURED OUTPUT
# ---------------------------------------------------------
class SearchQuery(BaseModel):
    query: str = Field(description="Search query string")
    filters: Dict[str, Any] = Field(default_factory=dict, description="Metadata filters")
    top_k: int = Field(default=10, description="Number of results")


class CalculatorInput(BaseModel):
    expression: str = Field(description="Math expression to evaluate")


class CodeExecution(BaseModel):
    code: str = Field(description="Python code to execute")
    timeout: int = Field(default=30, description="Timeout in seconds")


# Tool definitions para OpenAI
tools = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search for information",
            "parameters": SearchQuery.model_json_schema(),
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate math expression",
            "parameters": CalculatorInput.model_json_schema(),
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute Python code",
            "parameters": CodeExecution.model_json_schema(),
        }
    },
]

# Implementações das funções chamadas via tool calling
def execute_search(args: Dict[str, Any]) -> Dict[str, Any]:
    """Executa busca web simulada."""
    return {"results": [{"title": f"Result for {args.get('query', '')}", "snippet": f"Info about {args.get('query', '')}", "url": "http://example.com"}]}


def execute_calculator(args: Dict[str, Any]) -> Dict[str, Any]:
    """Executa cálculo matemático."""
    expression = args.get("expression", "")
    try:
        result = eval(expression, {"__builtins__": {}}, {"abs": abs, "round": round, "min": min, "max": max})
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}


def execute_code(args: Dict[str, Any]) -> Dict[str, Any]:
    """Executa código Python."""
    code = args.get("code", "")
    timeout = args.get("timeout", 30)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        f.flush()
        tmp_path = f.name
    try:
        result = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=timeout)
        return {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}
    except subprocess.TimeoutExpired:
        return {"error": "Code execution timed out"}
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------
# EXECUÇÃO COM FUNCTION CALLING
# ---------------------------------------------------------
def run_agent_with_tools(user_query: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant with tools."},
        {"role": "user", "content": user_query},
    ]

    for _ in range(5):  # Max 5 tool calls
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        msg = response.choices[0].message
        # Pydantic v2 usa model_dump(), v1 usa .dict()
        messages.append(msg.model_dump() if hasattr(msg, 'model_dump') else msg.dict())

        if not msg.tool_calls:
            return msg.content

        for tool_call in msg.tool_calls:
            # Executar função
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if func_name == "search":
                result = execute_search(args)
            elif func_name == "calculate":
                result = execute_calculator(args)
            elif func_name == "execute_code":
                result = execute_code(args)
            else:
                result = {"error": f"Unknown function: {func_name}"}

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            })

    return "Max iterations reached"


# ---------------------------------------------------------
# STRUCTURED OUTPUT (JSON Schema / Pydantic)
# ---------------------------------------------------------
class AnswerFormat(BaseModel):
    answer: str = Field(description="Final answer")
    confidence: float = Field(ge=0, le=1, description="Confidence 0-1")
    sources: List[str] = Field(default_factory=list, description="Source citations")
    reasoning: str = Field(description="Step-by-step reasoning")


def structured_generation(prompt: str) -> AnswerFormat:
    response = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format=AnswerFormat,
    )
    return response.choices[0].message.parsed
