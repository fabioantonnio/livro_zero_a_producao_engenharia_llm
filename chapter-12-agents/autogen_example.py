"""
AutoGen: Multi-agent conversation framework
pip install pyautogen
"""

import autogen
from typing import List, Dict

# ---------------------------------------------------------
# CONFIGURAÇÃO LLM
# ---------------------------------------------------------
config_list = [
    {"model": "gpt-4o-mini", "api_key": "YOUR_KEY"},
]

# ---------------------------------------------------------
# DEFINIR AGENTES
# ---------------------------------------------------------

# User Proxy (executa código, interage com usuário)
# Nota: human_input_mode="NEVER" pode não estar disponível em versões mais recentes do AutoGen
user_proxy = autogen.UserProxyAgent(
    name="User_Proxy",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=10,
    code_execution_config={"work_dir": "coding", "use_docker": False},
)

# Assistant Principal
assistant = autogen.AssistantAgent(
    name="Assistant",
    llm_config={"config_list": config_list},
    system_message="You are a helpful AI assistant. Solve tasks step by step."
)

# Agentes Especializados
coder = autogen.AssistantAgent(
    name="Coder",
    llm_config={"config_list": config_list},
    system_message="You are an expert Python programmer. Write clean, efficient code."
)

critic = autogen.AssistantAgent(
    name="Critic",
    llm_config={"config_list": config_list},
    system_message="You are a code reviewer. Find bugs, security issues, performance problems."
)

# ---------------------------------------------------------
# GROUP CHAT (Múltiplos agentes conversando)
# ---------------------------------------------------------
group_chat = autogen.GroupChat(
    agents=[user_proxy, coder, critic],
    messages=[],
    max_round=10,
    speaker_selection_method="auto",  # auto, round_robin, random
)

group_chat_manager = autogen.GroupChatManager(
    groupchat=group_chat,
    llm_config={"config_list": config_list},
)

# ---------------------------------------------------------
# EXECUTAR TAREFA
# ---------------------------------------------------------
task = """
Write a Python function to compute the nth Fibonacci number efficiently.
Include memoization, type hints, and docstring.
Then write unit tests.
"""

# Iniciar conversa
user_proxy.initiate_chat(group_chat_manager, message=task)

# ---------------------------------------------------------
# PATTERNS AVANÇADOS
# ---------------------------------------------------------

# 1. Nested Chat (sub-conversa)
def nested_chat_example():
    # Agente principal delega para sub-equipe
    manager = autogen.GroupChatManager(
        groupchat=autogen.GroupChat(
            agents=[coder, critic],
            messages=[],
            max_round=5,
        ),
        llm_config={"config_list": config_list},
    )

    # User proxy inicia chat aninhado
    user_proxy.initiate_chat(manager, message="Review this code for bugs")

# 2. Tool Use com Function Calling
# Nota: AutoGen 0.2+ usa função tools diretamente no llm_config
def get_weather(city: str) -> str:
    return f"Weather in {city}: Sunny, 25°C"

# Agente com tool (AutoGen 0.2+)
weather_agent = autogen.AssistantAgent(
    name="Weather_Agent",
    llm_config={"config_list": config_list, "tools": [get_weather]},
)

# 3. Teachable Agent (aprende com feedback)
# Nota: TeachableAgent pode não estar disponível em todas as versões do AutoGen
try:
    teachable_agent = autogen.TeachableAgent(
        name="Learner",
        llm_config={"config_list": config_list},
        teach_config={"verbosity": 1},
    )
except AttributeError:
    teachable_agent = None
    print("TeachableAgent não disponível nesta versão do AutoGen")
