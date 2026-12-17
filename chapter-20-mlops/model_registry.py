"""
Model Registry: Versionamento, Lineage, Artifacts, Signing
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum
import hashlib
import json
import sqlite3
from pathlib import Path


class ModelStage(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    DEPRECATED = "deprecated"


@dataclass
class ModelArtifact:
    """Arquivo artifact de um modelo"""
    name: str
    path: str
    size_bytes: int
    checksum: str  # SHA256
    type: str  # "weights", "config", "tokenizer", "quantization", "adapter"
    metadata: Dict = field(default_factory=dict)


@dataclass
class ModelVersion:
    """Versao de um modelo no registry"""
    model_name: str
    version: str  # Versao semantica: MAJOR.MINOR.PATCH
    stage: ModelStage
    created_at: datetime
    created_by: str
    git_commit: str
    git_tag: str = ""

    # Artifacts
    artifacts: List[ModelArtifact] = field(default_factory=list)

    # Lineage
    parent_model: str = ""  # Modelo base (ex: "llama-3-70b")
    training_data_hash: str = ""
    training_config_hash: str = ""

    # Metricas
    metrics: Dict[str, float] = field(default_factory=dict)
    eval_results: Dict = field(default_factory=dict)

    # Deploy
    deployed_at: Optional[datetime] = None
    deployed_by: str = ""
    endpoint_url: str = ""

    # Governanca
    risk_level: str = "low"  # low, medium, high, critical
    compliance_tags: List[str] = field(default_factory=list)
    approved_by: str = ""
    approved_at: Optional[datetime] = None

    # Assinatura
    signature: str = ""
    signer: str = ""


class ModelRegistry:
    """
    Registry de modelos com SQLite, artifacts, lineage e signing
    """

    def __init__(self, db_path: str = "model_registry.db", artifacts_dir: str = "artifacts"):
        self.db_path = db_path
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Inicializa o banco de dados SQLite"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS models (
                    model_name TEXT PRIMARY KEY,
                    description TEXT,
                    owner TEXT,
                    created_at TIMESTAMP,
                    tags TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS versions (
                    model_name TEXT,
                    version TEXT,
                    stage TEXT,
                    created_at TIMESTAMP,
                    created_by TEXT,
                    git_commit TEXT,
                    git_tag TEXT,
                    parent_model TEXT,
                    training_data_hash TEXT,
                    training_config_hash TEXT,
                    metrics TEXT,
                    eval_results TEXT,
                    deployed_at TIMESTAMP,
                    deployed_by TEXT,
                    endpoint_url TEXT,
                    risk_level TEXT,
                    compliance_tags TEXT,
                    approved_by TEXT,
                    approved_at TIMESTAMP,
                    signature TEXT,
                    signer TEXT,
                    PRIMARY KEY (model_name, version)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS artifacts (
                    model_name TEXT,
                    version TEXT,
                    name TEXT,
                    path TEXT,
                    size_bytes INTEGER,
                    checksum TEXT,
                    type TEXT,
                    metadata TEXT,
                    PRIMARY KEY (model_name, version, name)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS lineage (
                    model_name TEXT,
                    version TEXT,
                    parent_model TEXT,
                    parent_version TEXT,
                    relationship TEXT,
                    PRIMARY KEY (model_name, version, parent_model)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP,
                    user TEXT,
                    action TEXT,
                    model_name TEXT,
                    version TEXT,
                    details TEXT
                )
            """)

    def register_model(
        self,
        model_name: str,
        version: str,
        stage: ModelStage,
        created_by: str,
        git_commit: str,
        parent_model: str = "",
        artifacts: List[ModelArtifact] = None,
        metrics: Dict = None,
        eval_results: Dict = None,
        training_data_hash: str = "",
        training_config_hash: str = "",
        git_tag: str = "",
    ) -> ModelVersion:
        """Registra nova versao do modelo"""

        # Validar versionamento semantico
        if not self._validate_semver(version):
            raise ValueError(f"Versao semantica invalida: {version}")

        # Calcular hashes dos artifacts
        artifacts = artifacts or []
        for artifact in artifacts:
            artifact.checksum = self._compute_checksum(artifact.path)
            artifact.size_bytes = Path(artifact.path).stat().st_size

        version_obj = ModelVersion(
            model_name=model_name,
            version=version,
            stage=stage,
            created_at=datetime.utcnow(),
            created_by=created_by,
            git_commit=git_commit,
            git_tag=git_tag,
            parent_model=parent_model,
            training_data_hash=training_data_hash,
            training_config_hash=training_config_hash,
            artifacts=artifacts,
            metrics=metrics or {},
            eval_results=eval_results or {},
        )

        # Persistir
        self._save_version(version_obj)

        # Copiar artifacts para registry
        self._store_artifacts(model_name, version, artifacts)

        # Log de auditoria
        self._log_audit("register", model_name, version, created_by,
                       f"Registrado {model_name} v{version}")

        return version_obj

    def promote(self, model_name: str, version: str, target_stage: ModelStage,
                promoted_by: str, approval: str = "") -> ModelVersion:
        """Promove versao para novo stage"""
        version_obj = self.get_version(model_name, version)
        if not version_obj:
            raise ValueError(f"Versao {model_name} v{version} nao encontrada")

        # Validar transicao de stage
        valid_transitions = {
            ModelStage.DEVELOPMENT: [ModelStage.STAGING, ModelStage.ARCHIVED],
            ModelStage.STAGING: [ModelStage.PRODUCTION, ModelStage.DEVELOPMENT, ModelStage.ARCHIVED],
            ModelStage.PRODUCTION: [ModelStage.ARCHIVED, ModelStage.DEPRECATED],
            ModelStage.ARCHIVED: [ModelStage.DEVELOPMENT],
            ModelStage.DEPRECATED: [ModelStage.ARCHIVED],
        }

        if target_stage not in valid_transitions.get(version_obj.stage, []):
            raise ValueError(f"Transicao invalida: {version_obj.stage} -> {target_stage}")

        # Para PRODUCTION, requer aprovacao
        if target_stage == ModelStage.PRODUCTION:
            if not version_obj.approved_by:
                raise ValueError("Deploy em producao requer aprovacao")

        version_obj.stage = target_stage
        if target_stage == ModelStage.PRODUCTION:
            version_obj.deployed_at = datetime.utcnow()
            version_obj.deployed_by = promoted_by

        self._save_version(version_obj)
        self._log_audit("promote", version_obj.model_name, version, promoted_by,
                       f"Promovido para {target_stage.value}")

        return version_obj

    def get_version(self, model_name: str, version: str) -> Optional[ModelVersion]:
        """Recupera versao do modelo"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM versions WHERE model_name=? AND version=?",
                (model_name, version)
            ).fetchone()

            if not row:
                return None

            return self._row_to_version(row)

    def get_latest_version(self, model_name: str,
                           stage: ModelStage = None) -> Optional[ModelVersion]:
        """Recupera versao mais recente (opcionalmente por stage)"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT * FROM versions WHERE model_name=?"
            params = [model_name]

            if stage:
                query += " AND stage=?"
                params.append(stage.value)

            query += " ORDER BY created_at DESC LIMIT 1"
            row = conn.execute(query, params).fetchone()

            if not row:
                return None

            return self._row_to_version(row)

    def get_lineage(self, model_name: str, version: str) -> Dict:
        """Recupera lineage completo do modelo"""
        version_obj = self.get_version(model_name, version)
        if not version_obj:
            return {}

        lineage = {
            "model": model_name,
            "version": version,
            "parents": [],
            "children": [],
            "training_data": version_obj.training_data_hash,
            "training_config": version_obj.training_config_hash,
        }

        # Buscar pais
        current = version_obj
        while current.parent_model:
            parent = self.get_latest_version(current.parent_model)
            if parent:
                lineage["parents"].append({
                    "model": parent.model_name,
                    "version": parent.version,
                    "stage": parent.stage.value,
                })
                current = parent
            else:
                break

        return lineage

    def sign_version(self, model_name: str, version: str, signer: str,
                     private_key_path: str) -> ModelVersion:
        """Assina versao do modelo (cosign/GPG)"""
        version_obj = self.get_version(model_name, version)
        if not version_obj:
            raise ValueError("Versao nao encontrada")

        # Criar payload para assinatura
        payload = {
            "model_name": model_name,
            "version": version,
            "git_commit": version_obj.git_commit,
            "checksums": {a.name: a.checksum for a in version_obj.artifacts},
        }

        # Assinar (usando cosign ou GPG)
        import subprocess
        payload_json = json.dumps(payload, sort_keys=True)
        result = subprocess.run(
            ["cosign", "sign-blob", "--key", private_key_path],
            input=payload_json.encode(),
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(f"Assinatura falhou: {result.stderr}")

        version_obj.signature = result.stdout.strip()
        version_obj.signer = signer

        self._save_version(version_obj)
        self._log_audit("sign", model_name, version, signer, "Modelo assinado")

        return version_obj

    def verify_signature(self, model_name: str, version: str,
                         public_key_path: str) -> bool:
        """Verifica assinatura do modelo"""
        version_obj = self.get_version(model_name, version)
        if not version_obj or not version_obj.signature:
            return False

        payload = {
            "model_name": model_name,
            "version": version,
            "git_commit": version_obj.git_commit,
            "checksums": {a.name: a.checksum for a in version_obj.artifacts},
        }

        import subprocess
        payload_json = json.dumps(payload, sort_keys=True)
        result = subprocess.run(
            ["cosign", "verify-blob", "--key", public_key_path,
             "--signature", version_obj.signature],
            input=payload_json.encode(),
            capture_output=True
        )

        return result.returncode == 0

    # ---------------------------------------------------------
    # METODOS AUXILIARES
    # ---------------------------------------------------------
    def _validate_semver(self, version: str) -> bool:
        import re
        pattern = r'^\d+\.\d+\.\d+(-[a-zA-Z0-9.-]+)?(\+[a-zA-Z0-9.-]+)?$'
        return bool(re.match(pattern, version))

    def _compute_checksum(self, file_path: str) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _save_version(self, version: ModelVersion):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                version.model_name, version.version, version.stage.value,
                version.created_at.isoformat(), version.created_by,
                version.git_commit, version.git_tag, version.parent_model,
                version.training_data_hash, version.training_config_hash,
                json.dumps(version.metrics), json.dumps(version.eval_results),
                version.deployed_at.isoformat() if version.deployed_at else None,
                version.deployed_by, version.endpoint_url,
                version.risk_level, json.dumps(version.compliance_tags),
                version.approved_by,
                version.approved_at.isoformat() if version.approved_at else None,
                version.signature, version.signer
            ))

            # Salvar artifacts
            for artifact in version.artifacts:
                conn.execute("""
                    INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?,?,?,?,?)
                """, (
                    version.model_name, version.version, artifact.name,
                    artifact.path, artifact.size_bytes, artifact.checksum,
                    artifact.type, json.dumps(artifact.metadata)
                ))

    def _store_artifacts(self, model_name: str, version: str,
                        artifacts: List[ModelArtifact]):
        dest_dir = self.artifacts_dir / model_name / version
        dest_dir.mkdir(parents=True, exist_ok=True)

        for artifact in artifacts:
            src = Path(artifact.path)
            dst = dest_dir / artifact.name
            if src != dst:
                import shutil
                shutil.copy2(src, dst)

    def _log_audit(self, action: str, model_name: str, version: str,
                   user: str, details: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO audit_log (timestamp, user, action, model_name, version, details)
                VALUES (?,?,?,?,?,?)
            """, (datetime.utcnow().isoformat(), user, action, model_name, version, details))

    def _row_to_version(self, row: sqlite3.Row) -> ModelVersion:
        artifacts = []
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            artifact_rows = conn.execute(
                "SELECT * FROM artifacts WHERE model_name=? AND version=?",
                (row["model_name"], row["version"])
            ).fetchall()

            for ar in artifact_rows:
                artifacts.append(ModelArtifact(
                    name=ar["name"], path=ar["path"], size_bytes=ar["size_bytes"],
                    checksum=ar["checksum"], type=ar["type"],
                    metadata=json.loads(ar["metadata"])
                ))

        return ModelVersion(
            model_name=row["model_name"],
            version=row["version"],
            stage=ModelStage(row["stage"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            created_by=row["created_by"],
            git_commit=row["git_commit"],
            git_tag=row["git_tag"] or "",
            parent_model=row["parent_model"] or "",
            training_data_hash=row["training_data_hash"] or "",
            training_config_hash=row["training_config_hash"] or "",
            artifacts=artifacts,
            metrics=json.loads(row["metrics"] or "{}"),
            eval_results=json.loads(row["eval_results"] or "{}"),
            deployed_at=datetime.fromisoformat(row["deployed_at"]) if row["deployed_at"] else None,
            deployed_by=row["deployed_by"] or "",
            endpoint_url=row["endpoint_url"] or "",
            risk_level=row["risk_level"] or "low",
            compliance_tags=json.loads(row["compliance_tags"] or "[]"),
            approved_by=row["approved_by"] or "",
            approved_at=datetime.fromisoformat(row["approved_at"]) if row["approved_at"] else None,
            signature=row["signature"] or "",
            signer=row["signer"] or "",
        )
