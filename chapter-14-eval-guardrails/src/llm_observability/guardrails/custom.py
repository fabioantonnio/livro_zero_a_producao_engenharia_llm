"""
Guardrails leves customizados para produção
"""

from typing import Dict, List, Any, Callable, Optional
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
import re
import json


class GuardrailAction(Enum):
    EXCEPTION = "exception"
    REASK = "reask"
    FILTER = "filter"
    REDACT = "redact"
    LOG = "log"


@dataclass
class GuardrailResult:
    passed: bool
    message: str = ""
    corrected_value: Any = None
    metadata: Dict = field(default_factory=dict)


class Guardrail:
    def __init__(self, name: str, validator: Callable,
                 action: GuardrailAction = GuardrailAction.EXCEPTION,
                 reask_prompt: str = None):
        self.name = name
        self.validator = validator
        self.action = action
        self.reask_prompt = reask_prompt

    def check(self, value: Any) -> GuardrailResult:
        try:
            result = self.validator(value)
            if isinstance(result, tuple):
                passed, msg = result
            else:
                passed = bool(result)
                msg = ""

            if passed:
                return GuardrailResult(True, "OK", value)

            if self.action == GuardrailAction.REASK:
                return GuardrailResult(False, msg, None, {"reask_prompt": self.reask_prompt})
            elif self.action == GuardrailAction.REDACT:
                return GuardrailResult(False, msg, self._redact(value))
            elif self.action == GuardrailAction.FILTER:
                return GuardrailResult(False, msg, self._filter(value))
            else:
                return GuardrailResult(False, msg, value)
        except Exception as e:
            return GuardrailResult(False, f"Validator error: {e}", value)

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            return "[REDACTED]"
        return value

    def _filter(self, value: Any) -> Any:
        return None


class GuardrailsEngine:
    def __init__(self):
        self.guardrails: Dict[str, List[Guardrail]] = {}

    def add(self, field: str, guardrail: Guardrail):
        self.guardrails.setdefault(field, []).append(guardrail)

    def validate(self, data: Dict) -> Dict[str, List[GuardrailResult]]:
        results = {}
        for field, guardrails in self.guardrails.items():
            value = data.get(field)
            field_results = []
            for gr in guardrails:
                result = gr.check(value)
                field_results.append(result)
                if not result.passed and gr.action == GuardrailAction.EXCEPTION:
                    break
            results[field] = field_results
        return results

    def validate_all(self, data: Dict) -> bool:
        results = self.validate(data)
        for field, results_list in results.items():
            for r in results_list:
                if not r.passed:
                    return False
        return True


def length_validator(min_len: int = 0, max_len: int = None):
    def validator(value: str) -> bool:
        if not isinstance(value, str):
            return False
        if len(value) < min_len:
            return False
        if max_len and len(value) > max_len:
            return False
        return True
    return validator


def regex_validator(pattern: str, flags: int = 0):
    compiled = re.compile(pattern, flags)
    def validator(value: str) -> bool:
        return bool(compiled.match(value))
    return validator


def enum_validator(allowed: List[str]):
    def validator(value: str) -> bool:
        return value in allowed
    return validator


def range_validator(min_val: float = None, max_val: float = None):
    def validator(value: float) -> bool:
        if min_val is not None and value < min_val:
            return False
        if max_val is not None and value > max_val:
            return False
        return True
    return validator


def json_schema_validator(schema: Dict):
    import jsonschema
    def validator(value: Dict) -> bool:
        try:
            jsonschema.validate(value, schema)
            return True
        except:
            return False
    return validator


def pydantic_validator(model_class):
    def validator(value: Dict) -> bool:
        try:
            model_class(**value)
            return True
        except:
            return False
    return validator


class GuardrailChain:
    def __init__(self):
        self.steps: List[tuple] = []

    def add(self, condition: Callable, guardrail: Guardrail):
        self.steps.append((condition, guardrail))

    def execute(self, data: Dict) -> Dict:
        for condition, guardrail in self.steps:
            if condition(data):
                result = guardrail.check(data.get(guardrail.name))
                if not result.passed:
                    return {"passed": False, "guardrail": guardrail.name, "result": result}
        return {"passed": True}
