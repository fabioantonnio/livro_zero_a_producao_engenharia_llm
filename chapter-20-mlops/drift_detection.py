"""
Drift Detection: Data Drift, Concept Drift, Prediction Drift, Embedding Drift
"""

import numpy as np
import torch
from dataclasses import dataclass
from typing import Dict, List, Optional, Callable
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import mutual_info_score
import pandas as pd
from datetime import datetime


@dataclass
class DriftAlert:
    """Alerta de drift detectado"""
    drift_type: str  # "data", "concept", "prediction", "embedding"
    feature: str
    severity: str  # "low", "medium", "high", "critical"
    metric: str
    value: float
    threshold: float
    timestamp: str
    details: Dict


@dataclass
class DriftConfig:
    """Configuracao de thresholds de drift"""
    # Data Drift
    psi_threshold: float = 0.2  # Population Stability Index
    ks_threshold: float = 0.05  # Kolmogorov-Smirnov p-value
    jensen_shannon_threshold: float = 0.1

    # Concept Drift
    accuracy_drop_threshold: float = 0.05
    calibration_threshold: float = 0.1

    # Embedding Drift
    cosine_similarity_threshold: float = 0.95
    mmd_threshold: float = 0.1  # Maximum Mean Discrepancy

    # Prediction Drift
    prediction_shift_threshold: float = 0.1
    entropy_increase_threshold: float = 0.2


class DriftDetector:
    """Detector de drift para dados, conceito, predicoes e embeddings"""

    def __init__(self, config: DriftConfig = None):
        self.config = config or DriftConfig()
        self.reference_stats = {}
        self.reference_embeddings = None
        self.reference_predictions = None

    def set_reference(self, data: pd.DataFrame, embeddings: np.ndarray = None,
                      predictions: np.ndarray = None, labels: np.ndarray = None):
        """Define baseline de referencia"""
        self.reference_stats = self._compute_data_stats(data)
        self.reference_embeddings = embeddings
        self.reference_predictions = predictions
        self.reference_labels = labels

    def _compute_data_stats(self, data: pd.DataFrame) -> Dict:
        """Calcula estatísticas de referencia para features numericas/categoricas"""
        stats = {}
        for col in data.columns:
            if data[col].dtype in ['int64', 'float64']:
                stats[col] = {
                    'type': 'numeric',
                    'mean': data[col].mean(),
                    'std': data[col].std(),
                    'min': data[col].min(),
                    'max': data[col].max(),
                    'quantiles': data[col].quantile([0.25, 0.5, 0.75]).to_dict(),
                }
            else:
                # Categorica
                value_counts = data[col].value_counts(normalize=True)
                stats[col] = {
                    'type': 'categorical',
                    'distribution': value_counts.to_dict(),
                    'entropy': stats.entropy(value_counts.values),
                }
        return stats

    def check_data_drift(self, current_data: pd.DataFrame) -> List[DriftAlert]:
        """Detecta data drift comparando com referencia"""
        alerts = []
        current_stats = self._compute_data_stats(current_data)

        for feature, ref_stat in self.reference_stats.items():
            if feature not in current_stats:
                alerts.append(DriftAlert(
                    drift_type="data",
                    feature=feature,
                    severity="critical",
                    metric="missing_feature",
                    value=1.0,
                    threshold=0.0,
                    timestamp=datetime.utcnow().isoformat(),
                    details={"message": f"Feature {feature} missing in current data"}
                ))
                continue

            cur_stat = current_stats[feature]

            if ref_stat['type'] == 'numeric':
                # PSI (Population Stability Index)
                psi = self._calculate_psi(
                    current_data[feature].dropna(),
                    self._get_reference_samples(feature)
                )
                if psi > self.config.psi_threshold:
                    alerts.append(DriftAlert(
                        drift_type="data",
                        feature=feature,
                        severity="high" if psi > 0.5 else "medium",
                        metric="psi",
                        value=psi,
                        threshold=self.config.psi_threshold,
                        timestamp=datetime.utcnow().isoformat(),
                        details={"ref_mean": ref_stat['mean'], "cur_mean": cur_stat['mean']}
                    ))

                # KS Test
                ks_stat, ks_p = stats.ks_2samp(
                    current_data[feature].dropna(),
                    self._get_reference_samples(feature)
                )
                if ks_p < self.config.ks_threshold:
                    alerts.append(DriftAlert(
                        drift_type="data",
                        feature=feature,
                        severity="medium",
                        metric="ks_pvalue",
                        value=ks_p,
                        threshold=self.config.ks_threshold,
                        timestamp=datetime.utcnow().isoformat(),
                        details={"ks_statistic": ks_stat}
                    ))

            else:
                # Categorical: Jensen-Shannon Divergence
                ref_dist = np.array(list(ref_stat['distribution'].values()))
                cur_dist = np.array(list(cur_stat['distribution'].values()))
                # Align distributions
                all_keys = set(ref_stat['distribution'].keys()) | set(cur_stat['distribution'].keys())
                ref_aligned = np.array([ref_stat['distribution'].get(k, 0) for k in all_keys])
                cur_aligned = np.array([cur_stat['distribution'].get(k, 0) for k in all_keys])

                js_div = jensenshannon(ref_aligned, cur_aligned)
                if js_div > self.config.jensen_shannon_threshold:
                    alerts.append(DriftAlert(
                        drift_type="data",
                        feature=feature,
                        severity="high" if js_div > 0.2 else "medium",
                        metric="jensen_shannon",
                        value=js_div,
                        threshold=self.config.jensen_shannon_threshold,
                        timestamp=datetime.utcnow().isoformat(),
                        details={}
                    ))

        return alerts

    def check_embedding_drift(self, current_embeddings: np.ndarray) -> List[DriftAlert]:
        """Detecta drift em embeddings"""
        alerts = []

        if self.reference_embeddings is None:
            return alerts

        # Cosine similarity media
        ref_norm = self.reference_embeddings / (np.linalg.norm(self.reference_embeddings, axis=1, keepdims=True) + 1e-8)
        cur_norm = current_embeddings / (np.linalg.norm(current_embeddings, axis=1, keepdims=True) + 1e-8)

        # Sample para eficiencia
        n_samples = min(1000, len(ref_norm), len(cur_norm))
        ref_sample = ref_norm[np.random.choice(len(ref_norm), n_samples, replace=False)]
        cur_sample = cur_norm[np.random.choice(len(cur_norm), n_samples, replace=False)]

        # Cosine similarity matrix
        sim_matrix = ref_sample @ cur_sample.T
        mean_sim = sim_matrix.mean()

        if mean_sim < self.config.cosine_similarity_threshold:
            alerts.append(DriftAlert(
                drift_type="embedding",
                feature="embeddings",
                severity="high" if mean_sim < 0.9 else "medium",
                metric="cosine_similarity",
                value=mean_sim,
                threshold=self.config.cosine_similarity_threshold,
                timestamp=datetime.utcnow().isoformat(),
                details={"mean_cosine_similarity": mean_sim}
            ))

        # MMD (Maximum Mean Discrepancy)
        mmd = self._compute_mmd(self.reference_embeddings, current_embeddings)
        if mmd > self.config.mmd_threshold:
            alerts.append(DriftAlert(
                drift_type="embedding",
                feature="embeddings",
                severity="high" if mmd > 0.2 else "medium",
                metric="mmd",
                value=mmd,
                threshold=self.config.mmd_threshold,
                timestamp=datetime.utcnow().isoformat(),
                details={}
            ))

        return alerts

    def check_prediction_drift(self, current_predictions: np.ndarray,
                               current_labels: np.ndarray = None) -> List[DriftAlert]:
        """Detecta prediction drift"""
        alerts = []

        if self.reference_predictions is None:
            return alerts

        # Distribution shift
        ref_pred_dist = self._get_prediction_distribution(self.reference_predictions)
        cur_pred_dist = self._get_prediction_distribution(current_predictions)

        # Jensen-Shannon entre distribuicoes de predicao
        js_div = jensenshannon(ref_pred_dist, cur_pred_dist)
        if js_div > self.config.prediction_shift_threshold:
            alerts.append(DriftAlert(
                drift_type="prediction",
                feature="prediction_distribution",
                severity="high" if js_div > 0.2 else "medium",
                metric="jensen_shannon",
                value=js_div,
                threshold=self.config.prediction_shift_threshold,
                timestamp=datetime.utcnow().isoformat(),
                details={}
            ))

        # Entropy increase (uncertainty increase)
        ref_entropy = self._compute_entropy(self.reference_predictions)
        cur_entropy = self._compute_entropy(current_predictions)
        entropy_increase = cur_entropy - ref_entropy

        if entropy_increase > self.config.entropy_increase_threshold:
            alerts.append(DriftAlert(
                drift_type="prediction",
                feature="prediction_entropy",
                severity="medium",
                metric="entropy_increase",
                value=entropy_increase,
                threshold=self.config.entropy_increase_threshold,
                timestamp=datetime.utcnow().isoformat(),
                details={"ref_entropy": ref_entropy, "cur_entropy": cur_entropy}
            ))

        # Accuracy drop (se labels disponiveis)
        if current_labels is not None and self.reference_labels is not None:
            ref_acc = (self.reference_predictions.argmax(-1) == self.reference_labels).mean()
            cur_acc = (current_predictions.argmax(-1) == current_labels).mean()
            acc_drop = ref_acc - cur_acc

            if acc_drop > self.config.accuracy_drop_threshold:
                alerts.append(DriftAlert(
                    drift_type="concept",
                    feature="accuracy",
                    severity="critical" if acc_drop > 0.1 else "high",
                    metric="accuracy_drop",
                    value=acc_drop,
                    threshold=self.config.accuracy_drop_threshold,
                    timestamp=datetime.utcnow().isoformat(),
                    details={"ref_accuracy": ref_acc, "cur_accuracy": cur_acc}
                ))

        return alerts

    def check_all(self, current_data: pd.DataFrame,
                  current_embeddings: np.ndarray = None,
                  current_predictions: np.ndarray = None,
                  current_labels: np.ndarray = None) -> List[DriftAlert]:
        """Executa todos os checks de drift"""
        all_alerts = []
        all_alerts.extend(self.check_data_drift(current_data))
        if current_embeddings is not None:
            all_alerts.extend(self.check_embedding_drift(current_embeddings))
        if current_predictions is not None:
            all_alerts.extend(self.check_prediction_drift(current_predictions, current_labels))
        return all_alerts

    # ---------------------------------------------------------
    # METODOS AUXILIARES
    # ---------------------------------------------------------
    def _get_reference_samples(self, feature: str) -> np.ndarray:
        # Implementar: retorna amostras de referencia para feature
        return np.array([])

    def _calculate_psi(self, current: np.ndarray, reference: np.ndarray, bins: int = 10) -> float:
        """Population Stability Index"""
        # Bin edges baseados em reference
        _, bin_edges = np.histogram(reference, bins=bins)
        # Ensure edges cover range
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_hist, _ = np.histogram(reference, bins=bin_edges, density=True)
        cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)

        # Avoid division by zero
        ref_hist = ref_hist + 1e-10
        cur_hist = cur_hist + 1e-10

        psi = np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist))
        return psi

    def _compute_mmd(self, X: np.ndarray, Y: np.ndarray, kernel: str = 'rbf', gamma: float = 1.0) -> float:
        """Maximum Mean Discrepancy"""
        from sklearn.metrics.pairwise import rbf_kernel
        XX = rbf_kernel(X, X, gamma=gamma)
        YY = rbf_kernel(Y, Y, gamma=gamma)
        XY = rbf_kernel(X, Y, gamma=gamma)
        return XX.mean() + YY.mean() - 2 * XY.mean()

    def _get_prediction_distribution(self, predictions: np.ndarray) -> np.ndarray:
        """Distribuicao de predicoes (para classificacao)"""
        if predictions.ndim == 2:
            # Probabilidades -> classe mais provavel
            preds = predictions.argmax(axis=1)
        else:
            preds = predictions
        unique, counts = np.unique(preds, return_counts=True)
        dist = np.zeros(predictions.shape[-1] if predictions.ndim == 2 else len(unique))
        dist[unique] = counts / len(preds)
        return dist

    def _compute_entropy(self, predictions: np.ndarray) -> float:
        """Entropia media das predicoes"""
        if predictions.ndim == 2:
            probs = predictions
        else:
            # Converter para one-hot
            probs = np.zeros((len(predictions), predictions.max()+1))
            probs[np.arange(len(predictions)), predictions] = 1
        return -np.mean(np.sum(probs * np.log(probs + 1e-10), axis=1))
