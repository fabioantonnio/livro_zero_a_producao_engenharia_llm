"""
Tool Specification: Schema rigoroso, validação, documentação
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
import inspect
import time
import json


class ToolParameter(BaseModel):
    name: str
    type: str  # string, integer, number, boolean, array, object
    description: str
    required: bool = True
    default: Any = None
    enum: List[Any] = None
    pattern: str = None
    minimum: float = None
    maximum: float = None
    min_length: int = None
    max_length: int = None


class ToolSpec(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    description: str = Field(min_length=10, max_length=500)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    category: str = Field(default="general")
    parameters: List[ToolParameter] = Field(default_factory=list)
    returns: Dict[str, Any] = Field(default_factory=dict)
    examples: List[Dict] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    deprecated: bool = False
    author: str = "unknown"
    created_at: datetime = Field(default_factory=datetime.now)

    # Configuracoes de execucao
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_delay: float = 1.0
    idempotent: bool = False
    cache_ttl: int = 0  # 0 = no cache

    # Seguranca
    requires_auth: bool = False
    permissions: List[str] = Field(default_factory=list)  # RBAC
    sandbox: bool = True
    max_memory_mb: int = 512
    max_cpu_seconds: float = 10.0

    # Observabilidade
    trace_enabled: bool = True
    metrics_enabled: bool = True
