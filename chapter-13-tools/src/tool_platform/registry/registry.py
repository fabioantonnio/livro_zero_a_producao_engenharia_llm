"""
Tool Registry avancado: Versionamento, descoberta, composicao, RBAC
"""

from typing import Dict, List, Optional, Set, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import subprocess


class ToolStatus(Enum):
    DRAFT = "draft"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


@dataclass
class ToolVersion:
    version: str
    spec: 'ToolSpec'
    implementation: Callable
    changelog: str
    status: ToolStatus
    created_at: datetime
    created_by: str
    git_commit: str = ""
    test_results: Dict = field(default_factory=dict)
    performance: Dict = field(default_factory=dict)


@dataclass
class ToolSpec:
    name: str
    display_name: str
    description: str
    category: str
    tags: List[str] = field(default_factory=list)
    owner: str = "unknown"
    repository: str = ""
    documentation_url: str = ""

    # Versionamento
    versions: Dict[str, ToolVersion] = field(default_factory=dict)
    latest_stable: str = ""
    latest_beta: str = ""

    # Composicao
    dependencies: List[str] = field(default_factory=list)
    provides: List[str] = field(default_factory=list)

    # RBAC
    permissions: List[str] = field(default_factory=list)
    roles_allowed: List[str] = field(default_factory=list)


class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, ToolSpec] = {}
        self.categories: Dict[str, Set[str]] = {}
        self.permissions_index: Dict[str, Set[str]] = {}

    def register(self, spec: ToolSpec, implementation: Callable,
                 version: str = "1.0.0", changelog: str = "",
                 status: ToolStatus = ToolStatus.DRAFT,
                 created_by: str = "system") -> ToolVersion:
        """Registra nova versao de tool"""
        if spec.name not in self.tools:
            self.tools[spec.name] = spec
            self.categories.setdefault(spec.category, set()).add(spec.name)

        spec = self.tools[spec.name]

        if version in spec.versions:
            raise ValueError(f"Version {version} already exists for {spec.name}")

        for dep in spec.dependencies:
            if dep not in self.tools:
                raise ValueError(f"Dependency {dep} not found")

        tv = ToolVersion(
            version=version,
            spec=spec,
            implementation=implementation,
            changelog=changelog,
            status=status,
            created_at=datetime.now(),
            created_by=created_by,
            git_commit=self._get_git_commit(),
        )

        spec.versions[version] = tv

        if status == ToolStatus.PRODUCTION:
            spec.latest_stable = version
        elif status in (ToolStatus.STAGING, ToolStatus.TESTING):
            spec.latest_beta = version

        for perm in spec.permissions:
            self.permissions_index.setdefault(perm, set()).add(spec.name)

        return tv

    def promote(self, name: str, version: str, target_status: ToolStatus):
        """Promove versao (ex: STAGING -> PRODUCTION)"""
        spec = self.tools[name]
        tv = spec.versions[version]

        if target_status == ToolStatus.PRODUCTION:
            old_stable = spec.latest_stable
            if old_stable and old_stable != version:
                spec.versions[old_stable].status = ToolStatus.ARCHIVED

        tv.status = target_status

        if target_status == ToolStatus.PRODUCTION:
            spec.latest_stable = version
        elif target_status in (ToolStatus.STAGING, ToolStatus.TESTING):
            spec.latest_beta = version

    def get_tool(self, name: str, version: str = None,
                 required_permissions: List[str] = None) -> Optional[Callable]:
        """Busca implementacao com verificacao de permissao"""
        if name not in self.tools:
            return None

        spec = self.tools[name]

        if required_permissions:
            user_perms = set(required_permissions)
            required = set(spec.permissions)
            if not required.issubset(user_perms):
                raise PermissionError(f"Missing permissions: {required - user_perms}")

        if version is None:
            version = spec.latest_stable or spec.latest_beta or max(spec.versions.keys())

        if version not in spec.versions:
            raise ValueError(f"Version {version} not found for {name}")

        tv = spec.versions[version]
        if tv.status not in (ToolStatus.PRODUCTION, ToolStatus.STAGING):
            raise ValueError(f"Version {version} not available (status: {tv.status})")

        return tv.implementation

    def search(self, query: str = None, category: str = None,
               tags: List[str] = None, status: ToolStatus = None) -> List[ToolSpec]:
        """Busca tools"""
        results = []
        for spec in self.tools.values():
            if category and spec.category != category:
                continue
            if status:
                if not any(v.status == status for v in spec.versions.values()):
                    continue
            if tags and not all(t in spec.tags for t in tags):
                continue
            if query:
                q = query.lower()
                if q not in spec.name.lower() and q not in spec.description.lower():
                    continue
            results.append(spec)
        return results

    def get_dependency_graph(self) -> Dict[str, List[str]]:
        return {name: spec.dependencies for name, spec in self.tools.items()}

    def resolve_dependencies(self, tools: List[str]) -> List[str]:
        """Resolve ordem de execucao baseada em dependencias (topological sort)"""
        visited = set()
        temp = set()
        order = []

        def visit(tool_name):
            if tool_name in temp:
                raise ValueError(f"Circular dependency detected: {tool_name}")
            if tool_name in visited:
                return
            temp.add(tool_name)
            for dep in self.tools[tool_name].dependencies:
                visit(dep)
            temp.remove(tool_name)
            visited.add(tool_name)
            order.append(tool_name)

        for tool in tools:
            visit(tool)
        return order

    def compose(self, name: str, tools: List[str],
                composition_logic: Callable) -> Callable:
        """Compose multiple tools into a new tool"""
        for t in tools:
            if t not in self.tools:
                raise ValueError(f"Tool {t} not found")

        order = self.resolve_dependencies(tools)

        def composed(**kwargs):
            results = {}
            for tool_name in order:
                func = self.get_tool(tool_name)
                result = func(**{**kwargs, **results})
                results[tool_name] = result
            return composition_logic(results, kwargs)

        return composed

    def _get_git_commit(self) -> str:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5
            )
            return result.stdout.strip()[:8] if result.returncode == 0 else ""
        except:
            return ""


_global_registry = None


def get_registry() -> ToolRegistry:
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry
