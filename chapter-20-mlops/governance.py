"""
Governanca: Model Cards, Compliance, Audit, Explainability
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime
from enum import Enum
import hashlib
import json
import sqlite3


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ComplianceFramework(Enum):
    GDPR = "gdpr"
    LGPD = "lgpd"
    AI_ACT = "ai_act"
    HIPAA = "hipaa"
    SOC2 = "soc2"
    ISO27001 = "iso27001"


@dataclass
class ModelCard:
    """
    Model Card (Mitchell et al., 2019)
    Documento padronizado de documento do modelo
    """
    # Informacoes basicas
    model_name: str
    version: str
    model_type: str  # "causal_lm", "seq2seq", "encoder", etc.
    license: str
    owner: str
    contact: str
    created_at: datetime

    # Uso previsto
    intended_use: str
    primary_intended_users: List[str]
    out_of_scope_uses: List[str]

    # Dados de treino
    training_data: str  # Descricao
    training_data_source: str
    training_data_license: str
    training_data_size: str
    preprocessing: str

    # Avaliacao
    evaluation_datasets: List[str]
    evaluation_metrics: Dict[str, float]
    evaluation_slices: Dict[str, Dict] = field(default_factory=dict)

    # Consideracoes eticas
    bias_risks: List[str] = field(default_factory=list)
    fairness_constraints: List[str] = field(default_factory=list)
    privacy_considerations: List[str] = field(default_factory=list)
    security_considerations: List[str] = field(default_factory=list)

    # Impacto ambiental
    co2_emissions_kg: float = 0.0
    compute_hours: float = 0.0
    hardware_type: str = ""
    cloud_provider: str = ""

    # Limitacoes
    known_limitations: List[str] = field(default_factory=list)
    tradeoffs: List[str] = field(default_factory=list)

    # Adicional
    references: List[str] = field(default_factory=list)
    citation: str = ""

    def to_markdown(self) -> str:
        """Gera Model Card em Markdown"""
        md = f"# Model Card: {self.model_name} v{self.version}\n\n"
        md += f"**Owner:** {self.owner} | **License:** {self.license} | **Type:** {self.model_type}\n\n"

        sections = [
            ("## Intended Use", self.intended_use),
            ("## Training Data", self.training_data),
            ("## Evaluation", json.dumps(self.evaluation_metrics, indent=2)),
            ("## Ethical Considerations", "\n".join(f"- {r}" for r in self.bias_risks)),
            ("## Environmental Impact", f"CO2: {self.co2_emissions_kg:.1f} kg"),
            ("## Limitations", "\n".join(f"- {l}" for l in self.known_limitations)),
        ]

        for title, content in sections:
            md += f"{title}\n{content}\n\n"

        return md


@dataclass
class DataCard:
    """
    Data Card (documentacao de dataset)
    """
    dataset_name: str
    version: str
    description: str
    source: str
    license: str
    size: str  # ex: "100GB", "1M samples"
    modality: str  # "text", "image", "audio", "multimodal"
    languages: List[str]
    collection_date: str
    preprocessing: str
    anonymization: str
    consent: str
    bias_notes: str
    quality_checks: List[str]
    statistics: Dict


@dataclass
class ComplianceCheck:
    """
    Verificacao de compliance para um framework regulatorio
    """
    framework: ComplianceFramework
    requirement: str
    status: str  # "compliant", "non_compliant", "partial", "not_applicable"
    evidence: str
    assessed_by: str
    assessed_at: datetime
    remediation: str = ""


class GovernanceManager:
    """
    Gerenciador de governanca: Model Cards, Data Cards, Compliance, Audit
    """

    def __init__(self, registry: 'ModelRegistry'):
        self.registry = registry
        self.model_cards: Dict[str, ModelCard] = {}
        self.data_cards: Dict[str, DataCard] = {}
        self.compliance_checks: List[ComplianceCheck] = []

    def create_model_card(self, model_name: str, version: str,
                          card_data: Dict) -> ModelCard:
        """Cria Model Card para versao do modelo"""
        version_obj = self.registry.get_version(model_name, version)
        if not version_obj:
            raise ValueError("Model version not found")

        card = ModelCard(
            model_name=model_name,
            version=version,
            model_type=card_data.get("model_type", "causal_lm"),
            license=card_data.get("license", "Apache-2.0"),
            owner=card_data.get("owner", "unknown"),
            contact=card_data.get("contact", ""),
            created_at=datetime.utcnow(),
            intended_use=card_data.get("intended_use", ""),
            primary_intended_users=card_data.get("primary_intended_users", []),
            out_of_scope_uses=card_data.get("out_of_scope_uses", []),
            training_data=card_data.get("training_data", ""),
            training_data_source=card_data.get("training_data_source", ""),
            training_data_license=card_data.get("training_data_license", ""),
            training_data_size=card_data.get("training_data_size", ""),
            preprocessing=card_data.get("preprocessing", ""),
            evaluation_datasets=card_data.get("evaluation_datasets", []),
            evaluation_metrics=version_obj.metrics,
            evaluation_slices=card_data.get("evaluation_slices", {}),
            bias_risks=card_data.get("bias_risks", []),
            fairness_constraints=card_data.get("fairness_constraints", []),
            privacy_considerations=card_data.get("privacy_considerations", []),
            security_considerations=card_data.get("security_considerations", []),
            co2_emissions_kg=card_data.get("co2_emissions_kg", 0.0),
            compute_hours=card_data.get("compute_hours", 0.0),
            hardware_type=card_data.get("hardware_type", ""),
            cloud_provider=card_data.get("cloud_provider", ""),
            known_limitations=card_data.get("known_limitations", []),
            tradeoffs=card_data.get("tradeoffs", []),
            references=card_data.get("references", []),
        )

        self.model_cards[f"{model_name}:{version}"] = card
        return card

    def run_compliance_check(self, model_name: str, version: str,
                            frameworks: List[ComplianceFramework]) -> List[ComplianceCheck]:
        """Executa verificacoes de compliance"""
        version_obj = self.registry.get_version(model_name, version)
        if not version_obj:
            raise ValueError("Model version not found")

        checks = []

        for framework in frameworks:
            if framework == ComplianceFramework.GDPR:
                checks.extend(self._check_gdpr(model_name, version_obj))
            elif framework == ComplianceFramework.LGPD:
                checks.extend(self._check_lgpd(model_name, version_obj))
            elif framework == ComplianceFramework.AI_ACT:
                checks.extend(self._check_ai_act(model_name, version_obj))
            elif framework == ComplianceFramework.HIPAA:
                checks.extend(self._check_hipaa(model_name, version_obj))

        self.compliance_checks.extend(checks)
        return checks

    def _check_gdpr(self, model_name: str, version: 'ModelVersion') -> List[ComplianceCheck]:
        checks = []

        # Right to explanation
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.GDPR,
            requirement="Right to explanation (Art. 22)",
            status="compliant" if version.eval_results.get("explainability_score", 0) > 0.7 else "partial",
            evidence=f"Explainability score: {version.eval_results.get('explainability_score', 'N/A')}",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
        ))

        # Data minimization
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.GDPR,
            requirement="Data minimization (Art. 5)",
            status="compliant",
            evidence="Training data documented in Model Card",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
        ))

        # Right to erasure (model unlearning capability)
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.GDPR,
            requirement="Right to erasure (Art. 17) - Model unlearning",
            status="partial",
            evidence="Model unlearning not implemented",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
            remediation="Implement model unlearning pipeline",
        ))

        return checks

    def _check_lgpd(self, model_name: str, version: 'ModelVersion') -> List[ComplianceCheck]:
        checks = []

        # Transparencia
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.LGPD,
            requirement="Transparencia no tratamento de dados (Art. 9)",
            status="compliant" if f"{version.model_name}:{version.version}" in self.model_cards else "partial",
            evidence="Model Card available",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
        ))

        # Seguranca
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.LGPD,
            requirement="Seguranca da informacao (Art. 46)",
            status="partial",
            evidence="Security considerations documented",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
            remediation="Implement encryption at rest and in transit",
        ))

        return checks

    def _check_ai_act(self, model_name: str, version: 'ModelVersion') -> List[ComplianceCheck]:
        checks = []

        # Risk classification
        risk_level = version.risk_level
        is_high_risk = risk_level in ["high", "critical"]

        checks.append(ComplianceCheck(
            framework=ComplianceFramework.AI_ACT,
            requirement="Risk classification (Art. 6)",
            status="compliant" if version.risk_level else "non_compliant",
            evidence=f"Risk level: {risk_level}",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
        ))

        if is_high_risk:
            checks.append(ComplianceCheck(
                framework=ComplianceFramework.AI_ACT,
                requirement="High-risk AI system requirements (Art. 8-15)",
                status="partial",
                evidence="Model Card exists but full QMS not implemented",
                assessed_by="auto",
                assessed_at=datetime.utcnow(),
                remediation="Implement Quality Management System, CE marking",
            ))

        # Transparency
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.AI_ACT,
            requirement="Transparency obligations (Art. 13, 52)",
            status="compliant" if f"{version.model_name}:{version.version}" in self.model_cards else "partial",
            evidence="Model Card available",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
        ))

        return checks

    def _check_hipaa(self, model_name: str, version: 'ModelVersion') -> List[ComplianceCheck]:
        checks = []

        # PHI protection
        checks.append(ComplianceCheck(
            framework=ComplianceFramework.HIPAA,
            requirement="Protecao de PHI (Protected Health Information)",
            status="partial",
            evidence="No PHI handling implemented",
            assessed_by="auto",
            assessed_at=datetime.utcnow(),
            remediation="Implement PHI detection and redaction",
        ))

        return checks

    def generate_audit_report(self, model_name: str, version: str) -> Dict:
        """Gera relatorio de auditoria completo"""
        version_obj = self.registry.get_version(model_name, version)
        if not version_obj:
            return {"error": "Version not found"}

        # Lineage
        lineage = self.registry.get_lineage(model_name, version)

        # Model Card
        model_card = self.model_cards.get(f"{model_name}:{version}")

        # Compliance
        compliance = self.run_compliance_check(model_name, version,
                                              [ComplianceFramework.GDPR, ComplianceFramework.AI_ACT])

        # Audit log
        with sqlite3.connect(self.registry.db_path) as conn:
            conn.row_factory = sqlite3.Row
            audit_rows = conn.execute(
                "SELECT * FROM audit_log WHERE model_name=? AND version=? ORDER BY timestamp",
                (model_name, version)
            ).fetchall()
            audit_log = [dict(r) for r in audit_rows]

        return {
            "model_name": model_name,
            "version": version,
            "stage": version_obj.stage.value,
            "git_commit": version_obj.git_commit,
            "created_at": version_obj.created_at.isoformat(),
            "deployed_at": version_obj.deployed_at.isoformat() if version_obj.deployed_at else None,
            "lineage": lineage,
            "model_card": model_card.__dict__ if model_card else None,
            "compliance_checks": [c.__dict__ for c in compliance],
            "audit_log": audit_log,
            "risk_level": version_obj.risk_level,
            "metrics": version_obj.metrics,
            "eval_results": version_obj.eval_results,
        }
