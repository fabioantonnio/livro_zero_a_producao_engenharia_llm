"""
Prompt Registry: Versionamento, lineage, deployment
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
from datetime import datetime
import hashlib
import json
import sqlite3
from pathlib import Path

@dataclass
class PromptVersion:
    id: str
    name: str
    version: str
    content: str
    template_vars: List[str]
    metadata: Dict
    parent_id: Optional[str]
    created_at: str
    created_by: str
    metrics: Dict  # eval results
    status: str  # 'draft', 'staging', 'production', 'archived'
    git_commit: Optional[str] = None

class PromptRegistry:
    def __init__(self, db_path: str = "prompt_registry.db"):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prompts (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    version TEXT,
                    content TEXT,
                    template_vars TEXT,
                    metadata TEXT,
                    parent_id TEXT,
                    created_at TEXT,
                    created_by TEXT,
                    metrics TEXT,
                    status TEXT,
                    git_commit TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_name ON prompts(name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON prompts(status)")
    
    def register(self, prompt: PromptVersion) -> str:
        """Registra nova versão"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO prompts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                prompt.id, prompt.name, prompt.version, prompt.content,
                json.dumps(prompt.template_vars), json.dumps(prompt.metadata),
                prompt.parent_id, prompt.created_at, prompt.created_by,
                json.dumps(prompt.metrics), prompt.status, prompt.git_commit
            ))
        return prompt.id
    
    def get_latest(self, name: str, status: str = 'production') -> Optional[PromptVersion]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM prompts WHERE name=? AND status=? ORDER BY created_at DESC LIMIT 1",
                (name, status)
            ).fetchone()
        return self._row_to_version(row) if row else None
    
    def get_history(self, name: str) -> List[PromptVersion]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM prompts WHERE name=? ORDER BY created_at DESC",
                (name,)
            ).fetchall()
        return [self._row_to_version(r) for r in rows]
    
    def promote(self, prompt_id: str, target_status: str = 'production'):
        """Promove versão (ex: staging -> production)"""
        with sqlite3.connect(self.db_path) as conn:
            # Arquivar versão anterior em production
            conn.execute(
                "UPDATE prompts SET status='archived' WHERE status='production' AND name=(SELECT name FROM prompts WHERE id=?)",
                (prompt_id,)
            )
            # Promover
            conn.execute("UPDATE prompts SET status=? WHERE id=?", (target_status, prompt_id))
    
    def _row_to_version(self, row) -> PromptVersion:
        return PromptVersion(
            id=row[0], name=row[1], version=row[2], content=row[3],
            template_vars=json.loads(row[4]), metadata=json.loads(row[5]),
            parent_id=row[6], created_at=row[7], created_by=row[8],
            metrics=json.loads(row[9]), status=row[10], git_commit=row[11]
        )

# ---------------------------------------------------------
# FACTORY PARA CRIAR PROMPTS VERSIONADOS
# ---------------------------------------------------------
def create_prompt_version(
    name: str,
    content: str,
    template_vars: List[str],
    parent_id: str = None,
    metadata: Dict = None,
    created_by: str = "system",
) -> PromptVersion:
    # Gerar ID determinístico baseado no conteúdo
    content_hash = hashlib.sha256(content.encode()).hexdigest()[:12]
    timestamp = datetime.utcnow().isoformat()
    
    # Versão semântica baseada no parent
    version = "1.0.0"
    if parent_id:
        # Buscar parent e incrementar patch
        pass
    
    return PromptVersion(
        id=f"{name}-{content_hash}",
        name=name,
        version=version,
        content=content,
        template_vars=template_vars,
        metadata=metadata or {},
        parent_id=parent_id,
        created_at=timestamp,
        created_by=created_by,
        metrics={},
        status='draft',
    )
