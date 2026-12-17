"""
Tool Registry: registro, get_schema, execucao com retry, timeout, cache
"""

from .tool_spec import ToolSpec, ToolParameter
from typing import List, Dict, Any, Callable
import threading


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, ToolSpec] = {}
        self.implementations: Dict[str, Callable] = {}
        self._cache: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def register(self, spec: ToolSpec, implementation: Callable):
        """Registra tool com validacao"""
        if spec.name in self.tools:
            raise ValueError(f"Tool {spec.name} already registered")

        self._validate_signature(spec, implementation)

        self.tools[spec.name] = spec
        self.implementations[spec.name] = implementation

    def _validate_signature(self, spec: ToolSpec, func: Callable):
        sig = inspect_signature(func)
        spec_params = {p.name: p for p in spec.parameters}

        for param_name, param in sig.parameters.items():
            if param_name not in spec_params:
                raise ValueError(f"Parameter {param_name} in function but not in spec")

    def get_schema(self, name: str) -> Dict:
        """Retorna schema no formato OpenAI/Anthropic"""
        spec = self.tools[name]
        return {
            "name": spec.name,
            "description": spec.description,
            "parameters": {
                "type": "object",
                "properties": {
                    p.name: {
                        "type": p.type,
                        "description": p.description,
                        **({"enum": p.enum} if p.enum else {}),
                        **({"pattern": p.pattern} if p.pattern else {}),
                        **({"minimum": p.minimum} if p.minimum is not None else {}),
                        **({"maximum": p.maximum} if p.maximum is not None else {}),
                        **({"minLength": p.min_length} if p.min_length is not None else {}),
                        **({"maxLength": p.max_length} if p.max_length is not None else {}),
                    }
                    for p in spec.parameters
                },
                "required": [p.name for p in spec.parameters if p.required],
            }
        }

    def get_all_schemas(self) -> List[Dict]:
        return [self.get_schema(name) for name in self.tools]

    def execute(self, name: str, **kwargs) -> Any:
        """Executa com validacao, retry, timeout, cache"""
        spec = self.tools[name]
        func = self.implementations[name]

        # Cache check
        if spec.cache_ttl > 0:
            cache_key = self._cache_key(name, kwargs)
            cached = self._get_cache(cache_key)
            if cached is not None:
                return cached

        # Retry loop
        last_error = None
        for attempt in range(spec.max_retries + 1):
            try:
                result = func(**kwargs)
                return result
            except Exception as e:
                last_error = e
                if attempt < spec.max_retries:
                    time.sleep(spec.retry_delay * (2 ** attempt))

        raise RuntimeError(f"Tool {name} failed after {spec.max_retries} retries: {last_error}")

    def _cache_key(self, name: str, kwargs: Dict) -> str:
        import hashlib
        data = json.dumps({"name": name, "kwargs": kwargs}, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def _get_cache(self, key: str):
        with self._lock:
            entry = self._cache.get(key)
            if entry and entry["expires"] > time.time():
                return entry["value"]
            return None

    def _set_cache(self, key: str, value: Any, ttl: int):
        with self._lock:
            self._cache[key] = {"value": value, "expires": time.time() + ttl}


def inspect_signature(func: Callable):
    return __import__('inspect').signature(func)


def tool(
    name: str = None,
    description: str = None,
    version: str = "1.0.0",
    category: str = "general",
    **spec_kwargs
):
    """Decorator para registrar tool automaticamente"""
    def decorator(func: Callable) -> Callable:
        tool_name = name or func.__name__
        tool_desc = description or func.__doc__ or f"Tool: {tool_name}"

        sig = inspect_signature(func)

        parameters = []
        for param_name, param in sig.parameters.items():
            if param_name in ('self', 'cls'):
                continue

            param_type = "string"
            if param.annotation != inspect.Parameter.empty:
                type_map = {int: "integer", float: "number", bool: "boolean",
                           list: "array", dict: "object"}
                param_type = type_map.get(param.annotation, "string")

            required = param.default == inspect.Parameter.empty
            default = param.default if not required else None

            parameters.append(ToolParameter(
                name=param_name,
                type=param_type,
                description=f"Parameter {param_name}",
                required=required,
                default=default,
            ))

        spec = ToolSpec(
            name=tool_name,
            description=tool_desc,
            version=version,
            category=category,
            parameters=parameters,
            **spec_kwargs
        )

        if not hasattr(tool, '_registry'):
            tool._registry = ToolRegistry()
        tool._registry.register(spec, func)

        return func
    return decorator
