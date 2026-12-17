"""
ReAct Agent: Thought → Action → Observation loop
"""

from typing import List, Dict, Any, Callable, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json
import re
import os
import tempfile
import subprocess
import sys
import base64
import io


@dataclass
class ReActStep:
    thought: str
    action: str
    action_input: Dict
    observation: str


class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @property
    @abstractmethod
    def parameters_schema(self) -> Dict:
        pass

    @abstractmethod
    def execute(self, **kwargs) -> Any:
        pass


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self.tools[name]

    def get_schemas(self) -> List[Dict]:
        return [{"name": t.name, "description": t.description, "parameters": t.parameters_schema}
                for t in self.tools.values()]


class ReActAgent:
    def __init__(
        self,
        llm_generate: Callable,
        tools: ToolRegistry,
        max_steps: int = 10,
        stop_sequences: List[str] = None,
    ):
        self.llm = llm_generate
        self.tools = tools
        self.max_steps = max_steps
        self.stop_sequences = stop_sequences or ["Final Answer:"]

    def run(self, question: str) -> Dict:
        trajectory: List[ReActStep] = []

        for step_num in range(self.max_steps):
            # Construir prompt com histórico
            prompt = self._build_prompt(question, trajectory)

            # Gerar próximo passo
            response = self.llm(prompt, temperature=0, stop=self.stop_sequences)

            # Parsear thought/action/observation
            thought, action, action_input = self._parse_response(response)

            if action == "Final Answer":
                return {
                    'answer': action_input.get('answer', ''),
                    'trajectory': trajectory,
                    'steps': step_num + 1,
                }

            # Executar action
            if action in self.tools.tools:
                try:
                    observation = self.tools.get(action).execute(**action_input)
                    observation = str(observation)
                except Exception as e:
                    observation = f"Error: {str(e)}"
            else:
                observation = f"Unknown tool: {action}. Available: {list(self.tools.tools.keys())}"

            trajectory.append(ReActStep(thought, action, action_input, observation))

        return {'answer': 'Max steps reached', 'trajectory': trajectory, 'steps': self.max_steps}

    def _build_prompt(self, question: str, trajectory: List[ReActStep]) -> str:
        tool_descs = "\n".join([f"- {t.name}: {t.description}" for t in self.tools.tools.values()])

        history = ""
        for step in trajectory:
            history += f"Thought: {step.thought}\n"
            history += f"Action: {step.action}\n"
            history += f"Action Input: {json.dumps(step.action_input)}\n"
            history += f"Observation: {step.observation}\n\n"

        return f"""You are an agent that can use tools to answer questions.

Available tools:
{tool_descs}

Format:
Thought: <your reasoning>
Action: <tool_name>
Action Input: {{"param": "value"}}
Observation: <result>

Question: {question}

{history}Thought:"""

    def _parse_response(self, response: str) -> Tuple[str, str, Dict]:
        # Parse thought
        thought_match = re.search(r'Thought:\s*(.+?)(?:\nAction:|$)', response, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else ""

        # Parse action (captura nome completo, ex: "Final Answer")
        action_match = re.search(r'Action:\s*(\S.*)', response)
        action = action_match.group(1).strip() if action_match else ""

        # Parse action input
        input_match = re.search(r'Action Input:\s*(\{.+?\})', response, re.DOTALL)
        action_input = {}
        if input_match:
            try:
                action_input = json.loads(input_match.group(1))
            except:
                pass

        return thought, action, action_input


# ---------------------------------------------------------
# EXEMPLOS DE TOOLS
# ---------------------------------------------------------

class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate mathematical expressions"
    parameters_schema = {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}

    def execute(self, expression: str) -> float:
        # Safe eval (restricted)
        import math
        allowed_names = {
            'abs': abs, 'round': round, 'min': min, 'max': max,
            'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
            'sqrt': math.sqrt, 'log': math.log, 'log10': math.log10,
            'exp': math.exp, 'pow': pow, 'pi': math.pi, 'e': math.e,
        }
        # Restrict builtins to prevent code injection
        # NOTE: eval() is still potentially unsafe; use ast.literal_eval or a proper parser in production
        return eval(expression, {"__builtins__": {}}, allowed_names)


class SearchTool(Tool):
    name = "search"
    description = "Search the web for information"
    parameters_schema = {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}

    def execute(self, query: str, top_k: int = 5) -> List[Dict]:
        # Implementar busca real (Serper, Bing, etc.)
        return [{"title": "Result", "snippet": f"Info about {query}", "url": "http://example.com"}]


class CodeExecutorTool(Tool):
    name = "code_executor"
    description = "Execute Python code and return output"
    parameters_schema = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}

    def execute(self, code: str) -> str:
        # Executar código em subprocess isolado com timeout
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            f.flush()
            tmp_path = f.name
        try:
            result = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True, text=True, timeout=30,
            )
            return result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out (30s)"
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
