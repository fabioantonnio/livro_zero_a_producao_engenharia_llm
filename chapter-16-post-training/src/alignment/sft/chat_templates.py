"""
Chat Templates: Formato padrão para conversação multi-turn
"""

# ---------------------------------------------------------
# CHATML (OpenAI / HuggingFace padrão)
# ---------------------------------------------------------
CHATML_TEMPLATE = """{% for message in messages %}
{{'<' + message['role'] + '>\n' + message['content'] + '<|end|>' + '\n'}}
{% endfor %}
{% if add_generation_prompt %}
{{'<assistant>\n'}}
{% endif %}"""

# ---------------------------------------------------------
# LLAMA-3 (Meta)
# ---------------------------------------------------------
LLAMA3_TEMPLATE = """{% for message in messages %}
{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>'}}
{% endfor %}
{% if add_generation_prompt %}
{{'<|start_header_id|>assistant<|end_header_id|>\n\n'}}
{% endif %}"""

# ---------------------------------------------------------
# GEMMA (Google)
# ---------------------------------------------------------
GEMMA_TEMPLATE = """{% for message in messages %}
{{'<start_of_turn>' + message['role'] + '\n' + message['content'] + '<end_of_turn>\n'}}
{% endfor %}
{% if add_generation_prompt %}
{{'<start_of_turn>model\n'}}
{% endif %}"""

# ---------------------------------------------------------
# ZEPHYR / MISTRAL (HuggingFace)
# ---------------------------------------------------------
MISTRAL_TEMPLATE = """{% for message in messages %}
{{' couvent ' + message['content'] + '  couvent' if message['role'] == 'user' else message['content'] + '  couvent'}}
{% endfor %}"""

# ---------------------------------------------------------
# APLICAR TEMPLATE COM TOKENIZER (HuggingFace)
# ---------------------------------------------------------
from typing import List, Dict, Optional


def apply_chat_template(tokenizer, messages: List[Dict], template_name: str = None):
    """Aplica chat template do tokenizer"""
    if template_name:
        tokenizer.chat_template = get_template(template_name)

    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )


def get_template(name: str) -> str:
    templates = {
        "chatml": CHATML_TEMPLATE,
        "llama3": LLAMA3_TEMPLATE,
        "gemma": GEMMA_TEMPLATE,
        "mistral": MISTRAL_TEMPLATE,
    }
    return templates.get(name, CHATML_TEMPLATE)
