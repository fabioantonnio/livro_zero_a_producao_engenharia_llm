"""
LangGraph: Orquestração baseada em grafo com estado
pip install langgraph langchain-core
"""

from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import json


# ---------------------------------------------------------
# 1. DEFINIR ESTADO
# ---------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    # Campos customizados
    question: str
    plan: List[str]
    current_step: int
    retrieved_docs: List[Dict]


# ---------------------------------------------------------
# 2. DEFINIR TOOLS
# ---------------------------------------------------------
@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    # Implementar busca real
    return f"Web results for: {query}"


@tool
def calculator(expression: str) -> float:
    """Evaluate math expression safely."""
    import math
    allowed_names = {
        'abs': abs, 'round': round, 'min': min, 'max': max,
        'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
        'sqrt': math.sqrt, 'log': math.log, 'log10': math.log10,
        'exp': math.exp, 'pow': pow, 'pi': math.pi, 'e': math.e,
    }
    return eval(expression, {"__builtins__": {}}, allowed_names)


@tool
def retrieve_docs(query: str) -> str:
    """Retrieve documents from vector store."""
    return f"Docs for: {query}"


tools = [search_web, calculator, retrieve_docs]
tool_map = {t.name: t for t in tools}

# ---------------------------------------------------------
# 3. DEFINIR NÓS (Nodes)
# ---------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)


def planner_node(state: AgentState) -> AgentState:
    """Planner: cria plano de sub-tasks"""
    question = state['question']
    response = llm.invoke([
        {"role": "system", "content": "Create a step-by-step plan. Output JSON with 'steps' array."},
        {"role": "user", "content": question}
    ])
    plan = json.loads(response.content)['steps']
    return {'plan': plan, 'current_step': 0}


def executor_node(state: AgentState) -> AgentState:
    """Executor: executa passo atual usando tools"""
    step_idx = state['current_step']
    plan = state['plan']

    if step_idx >= len(plan):
        return {'current_step': len(plan)}  # Done

    step = plan[step_idx]
    # LLM decide qual tool usar e executa
    response = llm.invoke([
        {"role": "system", "content": f"Execute step: {step}. Use tools if needed."},
        {"role": "user", "content": f"Current step: {step}"}
    ])

    # Processar tool calls
    if response.tool_calls:
        tool_results = []
        for tc in response.tool_calls:
            tool_name = tc.get('name', tc.get('function', {}).get('name', ''))
            tc_args = tc.get('arguments', tc.get('function', {}).get('arguments', '{}'))
            if isinstance(tc_args, str):
                try:
                    tc_args = json.loads(tc_args)
                except json.JSONDecodeError:
                    tc_args = {}
            tool_func = tool_map.get(tool_name)
            if tool_func:
                result = tool_func.invoke(tc_args)
                tool_results.append(ToolMessage(content=str(result), tool_call_id=tc.get('id', tc.get('id', ''))))
            else:
                tool_results.append(ToolMessage(content=f"Unknown tool: {tool_name}", tool_call_id=tc.get('id', tc.get('id', ''))))

        return {
            'messages': [response] + tool_results,
            'current_step': step_idx + 1
        }

    return {'messages': [response], 'current_step': step_idx + 1}


def critic_node(state: AgentState) -> AgentState:
    """Critic: avalia se plano completo ou precisa replan"""
    # Lógica de avaliação
    return state


# ---------------------------------------------------------
# 4. CONSTRUIR GRAFO
# ---------------------------------------------------------
workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("critic", critic_node)

workflow.set_entry_point("planner")
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", "critic")

# Conditional edges
def should_continue(state: AgentState) -> str:
    if state['current_step'] >= len(state.get('plan', [])):
        return "end"
    return "executor"

workflow.add_conditional_edges(
    "critic",
    should_continue,
    {"executor": "executor", "end": END}
)

app = workflow.compile()

# ---------------------------------------------------------
# 5. EXECUTAR
# ---------------------------------------------------------
result = app.invoke({
    "question": "What's the population of Tokyo and what's 10% of it?",
    "messages": [],
    "plan": [],
    "current_step": 0,
    "retrieved_docs": [],
})
print(result)
