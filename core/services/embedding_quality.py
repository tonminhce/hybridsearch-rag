"""
Embedding Quality Monitoring for Production RAG Systems.

This module provides:
1. Real-time embedding quality assessment
2. Anomaly detection in embeddings
3. Quality metrics and statistics
4. Alerts for degraded embedding quality

Critical for production:
- Detect when embeddings are poor quality
- Monitor for model drift
- Track embedding distribution changes
- Ensure retrieval quality over time
"""

import logging
import hashlib
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque
import numpy as np


@dataclass
class EmbeddingQualityMetrics:
    """Metrics for a single embedding."""
    vector_norm: float              # L2 norm
    sparsity: float                 # Ratio of near-zero values
    entropy: float                  # Distribution entropy
    max_value: float
    min_value: float
    std_dev: float
    dimension: int
    is_anomaly: bool = False
    anomaly_reasons: List[str] = field(default_factory=list)


@dataclass
class BatchQualityReport:
    """Quality report for a batch of embeddings."""
    batch_size: int
    avg_norm: float
    norm_std: float
    avg_sparsity: float
    avg_entropy: float
    anomaly_count: int
    anomaly_rate: float
    processing_time: float
    timestamp: datetime
    warnings: List[str] = field(default_factory=list)
    
    def is_healthy(self) -> bool:
        """Check if batch quality is acceptable."""
        return (
            self.anomaly_rate < 0.1 and  # Less than 10% anomalies
            self.avg_norm > 0.1 and      # Embeddings not too small
            self.avg_norm < 100 and      # Embeddings not too large
            len(self.warnings) == 0
        )


class EmbeddingQualityMonitor:
    """
    Production-grade embedding quality monitoring.
    
    Monitors for:
    1. Zero/NaN embeddings
    2. Abnormal norms (too large/small)
    3. Low diversity embeddings
    4. Distribution shifts over time
    5. Anomalous patterns
    """
    
    def __init__(
        self,
        expected_dimension: Optional[int] = None,
        norm_range: Tuple[float, float] = (0.5, 50.0),
        max_sparsity: float = 0.5,
        window_size: int = 1000,
        alert_threshold: float = 0.1
    ):
        self.expected_dimension = expected_dimension
        self.norm_range = norm_range
        self.max_sparsity = max_sparsity
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        
        self.logger = logging.getLogger(__name__)
        
        # Rolling statistics
        self.recent_norms: deque = deque(maxlen=window_size)
        self.recent_entropies: deque = deque(maxlen=window_size)
        self.anomaly_history: deque = deque(maxlen=window_size)
        
        # Baseline statistics (computed from initial samples)
        self.baseline_mean_norm: Optional[float] = None
        self.baseline_std_norm: Optional[float] = None
        self.baseline_samples: int = 0
        
        # Alerts
        self.active_alerts: List[Dict[str, Any]] = []
    
    def analyze_embedding(
        self, 
        embedding: List[float],
        text_preview: Optional[str] = None
    ) -> EmbeddingQualityMetrics:
        """
        Analyze quality of a single embedding.
        
        Args:
            embedding: The embedding vector
            text_preview: Optional text that was embedded (for debugging)
            
        Returns:
            EmbeddingQualityMetrics with quality assessment
        """
        arr = np.array(embedding)
        
        # Basic metrics
        norm = float(np.linalg.norm(arr))
        std_dev = float(np.std(arr))
        max_val = float(np.max(arr))
        min_val = float(np.min(arr))
        
        # Sparsity (ratio of near-zero values)
        near_zero_threshold = 0.001
        sparsity = float(np.sum(np.abs(arr) < near_zero_threshold) / len(arr))
        
        # Entropy (distribution uniformity)
        entropy = self._calculate_entropy(arr)
        
        # Check for anomalies
        is_anomaly = False
        anomaly_reasons = []
        
        # Check 1: Zero or NaN embedding
        if norm < 0.001 or np.isnan(norm):
            is_anomaly = True
            anomaly_reasons.append("Zero or NaN embedding")
        
        # Check 2: Norm out of expected range
        elif norm < self.norm_range[0] or norm > self.norm_range[1]:
            is_anomaly = True
            anomaly_reasons.append(f"Norm {norm:.2f} outside range {self.norm_range}")
        
        # Check 3: Too sparse
        if sparsity > self.max_sparsity:
            is_anomaly = True
            anomaly_reasons.append(f"High sparsity: {sparsity:.2%}")
        
        # Check 4: Dimension mismatch
        if self.expected_dimension and len(arr) != self.expected_dimension:
            is_anomaly = True
            anomaly_reasons.append(
                f"Dimension {len(arr)} != expected {self.expected_dimension}"
            )
        
        # Check 5: Statistical anomaly (if baseline exists)
        if self.baseline_mean_norm is not None:
            z_score = abs(norm - self.baseline_mean_norm) / (self.baseline_std_norm + 1e-10)
            if z_score > 3:  # More than 3 standard deviations
                is_anomaly = True
                anomaly_reasons.append(f"Statistical outlier (z={z_score:.2f})")
        
        # Update rolling statistics
        self.recent_norms.append(norm)
        self.recent_entropies.append(entropy)
        self.anomaly_history.append(is_anomaly)
        
        # Update baseline if in learning phase
        if self.baseline_samples < 100:
            self._update_baseline(norm)
        
        metrics = EmbeddingQualityMetrics(
            vector_norm=norm,
            sparsity=sparsity,
            entropy=entropy,
            max_value=max_val,
            min_value=min_val,
            std_dev=std_dev,
            dimension=len(arr),
            is_anomaly=is_anomaly,
            anomaly_reasons=anomaly_reasons
        )
        
        if is_anomaly:
            self.logger.warning(
                f"Anomalous embedding detected: {anomaly_reasons}. "
                f"Text: {text_preview[:50] if text_preview else 'N/A'}..."
            )
        
        return metrics
    
    def analyze_batch(
        self,
        embeddings: List[List[float]],
        texts: Optional[List[str]] = None
    ) -> BatchQualityReport:
        """
        Analyze quality of a batch of embeddings.
        
        Returns comprehensive report suitable for logging/alerting.
        """
        start_time = time.time()
        
        if not embeddings:
            return BatchQualityReport(
                batch_size=0,
                avg_norm=0,
                norm_std=0,
                avg_sparsity=0,
                avg_entropy=0,
                anomaly_count=0,
                anomaly_rate=0,
                processing_time=0,
                timestamp=datetime.now(),
                warnings=["Empty batch"]
            )
        
        metrics_list = []
        for i, emb in enumerate(embeddings):
            text = texts[i] if texts else None
            metrics = self.analyze_embedding(emb, text)
            metrics_list.append(metrics)
        
        # Aggregate statistics
        norms = [m.vector_norm for m in metrics_list]
        sparsities = [m.sparsity for m in metrics_list]
        entropies = [m.entropy for m in metrics_list]
        anomalies = [m for m in metrics_list if m.is_anomaly]
        
        warnings = []
        
        # Check for batch-level issues
        anomaly_rate = len(anomalies) / len(embeddings)
        
        if anomaly_rate > self.alert_threshold:
            warnings.append(
                f"High anomaly rate: {anomaly_rate:.1%} "
                f"({len(anomalies)}/{len(embeddings)})"
            )
            self._create_alert("high_anomaly_rate", anomaly_rate)
        
        # Check for low diversity (all embeddings too similar)
        if len(set(tuple(e[:10]) for e in embeddings)) < len(embeddings) * 0.5:
            warnings.append("Low embedding diversity - possible issue with model or preprocessing")
        
        processing_time = time.time() - start_time
        
        report = BatchQualityReport(
            batch_size=len(embeddings),
            avg_norm=float(np.mean(norms)),
            norm_std=float(np.std(norms)),
            avg_sparsity=float(np.mean(sparsities)),
            avg_entropy=float(np.mean(entropies)),
            anomaly_count=len(anomalies),
            anomaly_rate=anomaly_rate,
            processing_time=processing_time,
            timestamp=datetime.now(),
            warnings=warnings
        )
        
        self.logger.info(
            f"Batch quality: {len(embeddings)} embeddings, "
            f"avg_norm={report.avg_norm:.2f}, "
            f"anomaly_rate={report.anomaly_rate:.1%}, "
            f"time={processing_time:.2f}s"
        )
        
        return report
    
    def _calculate_entropy(self, arr: np.ndarray) -> float:
        """Calculate entropy of embedding distribution."""
        # Normalize to probability-like distribution
        arr_abs = np.abs(arr)
        arr_sum = np.sum(arr_abs)
        
        if arr_sum == 0:
            return 0.0
        
        probs = arr_abs / arr_sum
        
        # Calculate entropy (with small epsilon to avoid log(0))
        epsilon = 1e-10
        entropy = -np.sum(probs * np.log(probs + epsilon))
        
        # Normalize by max entropy
        max_entropy = np.log(len(arr))
        
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0
    
    def _update_baseline(self, norm: float):
        """Update baseline statistics during learning phase."""
        self.baseline_samples += 1
        
        if self.baseline_mean_norm is None:
            self.baseline_mean_norm = norm
            self.baseline_std_norm = 0
        else:
            # Welford's online algorithm for mean and variance
            delta = norm - self.baseline_mean_norm
            self.baseline_mean_norm += delta / self.baseline_samples
            
            if self.baseline_samples > 1:
                # Update running variance
                delta2 = norm - self.baseline_mean_norm
                self.baseline_std_norm = np.sqrt(
                    (self.baseline_std_norm ** 2 * (self.baseline_samples - 2) + 
                     delta * delta2) / (self.baseline_samples - 1)
                )
    
    def _create_alert(self, alert_type: str, value: Any):
        """Create a new alert."""
        alert = {
            "type": alert_type,
            "value": value,
            "timestamp": datetime.now(),
            "acknowledged": False
        }
        
        self.active_alerts.append(alert)
        self.logger.error(f"ALERT: {alert_type} = {value}")
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get overall health status of embedding quality."""
        if len(self.recent_norms) < 10:
            return {
                "status": "initializing",
                "samples": len(self.recent_norms),
                "message": "Collecting baseline samples"
            }
        
        recent_anomaly_rate = sum(self.anomaly_history) / len(self.anomaly_history)
        
        if recent_anomaly_rate > 0.2:
            status = "critical"
        elif recent_anomaly_rate > 0.1:
            status = "warning"
        elif recent_anomaly_rate > 0.05:
            status = "degraded"
        else:
            status = "healthy"
        
        return {
            "status": status,
            "samples_analyzed": len(self.recent_norms),
            "recent_anomaly_rate": recent_anomaly_rate,
            "avg_norm": float(np.mean(self.recent_norms)),
            "avg_entropy": float(np.mean(self.recent_entropies)),
            "baseline_norm": self.baseline_mean_norm,
            "active_alerts": len([a for a in self.active_alerts if not a["acknowledged"]]),
            "timestamp": datetime.now().isoformat()
        }
    
    def get_alerts(self, unacknowledged_only: bool = True) -> List[Dict[str, Any]]:
        """Get active alerts."""
        if unacknowledged_only:
            return [a for a in self.active_alerts if not a["acknowledged"]]
        return list(self.active_alerts)
    
    def acknowledge_alert(self, alert_index: int):
        """Acknowledge an alert."""
        if 0 <= alert_index < len(self.active_alerts):
            self.active_alerts[alert_index]["acknowledged"] = True
    
    def reset_baseline(self):
        """Reset baseline statistics (e.g., after model change)."""
        self.baseline_mean_norm = None
        self.baseline_std_norm = None
        self.baseline_samples = 0
        self.recent_norms.clear()
        self.recent_entropies.clear()
        self.anomaly_history.clear()
        self.active_alerts.clear()
        self.logger.info("Baseline reset - starting new learning phase")


class EmbeddingSimilarityValidator:
    """
    Validate embedding similarity for quality assurance.
    
    Checks:
    - Similar texts should have similar embeddings
    - Different texts should have different embeddings
    - Query-document similarity should be meaningful
    """
    
    def __init__(self, embedding_model: Any = None):
        self.embedding_model = embedding_model
        self.logger = logging.getLogger(__name__)
    
    def validate_similarity_coherence(
        self,
        texts: List[str],
        embeddings: List[List[float]]
    ) -> Dict[str, Any]:
        """
        Validate that embeddings preserve semantic similarity.
        
        Returns validation results with any issues found.
        """
        if len(texts) != len(embeddings) or len(texts) < 2:
            return {"valid": False, "error": "Insufficient data for validation"}
        
        results = {
            "valid": True,
            "issues": [],
            "similarity_stats": {}
        }
        
        # Compute pairwise similarities
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = self._cosine_similarity(
                    np.array(embeddings[i]),
                    np.array(embeddings[j])
                )
                similarities.append({
                    "text_i": texts[i][:50],
                    "text_j": texts[j][:50],
                    "similarity": sim
                })
        
        if similarities:
            sims = [s["similarity"] for s in similarities]
            results["similarity_stats"] = {
                "min": min(sims),
                "max": max(sims),
                "mean": np.mean(sims),
                "std": np.std(sims)
            }
            
            # Check for issues
            if max(sims) - min(sims) < 0.1:
                results["valid"] = False
                results["issues"].append(
                    "Low similarity variance - embeddings may not be differentiating content"
                )
            
            if np.mean(sims) > 0.95:
                results["valid"] = False
                results["issues"].append(
                    "All embeddings too similar - possible model issue"
                )
        
        return results
    
    def validate_query_document_alignment(
        self,
        query: str,
        query_embedding: List[float],
        documents: List[str],
        document_embeddings: List[List[float]],
        relevance_scores: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Validate that query-document similarities align with relevance.
        
        Args:
            query: The search query
            query_embedding: Query embedding
            documents: List of documents
            document_embeddings: Document embeddings
            relevance_scores: Optional ground truth relevance (0-1)
            
        Returns:
            Validation results
        """
        similarities = [
            self._cosine_similarity(
                np.array(query_embedding),
                np.array(doc_emb)
            )
            for doc_emb in document_embeddings
        ]
        
        results = {
            "query": query[:50],
            "similarities": similarities,
            "ranked_indices": np.argsort(similarities)[::-1].tolist(),
        }
        
        if relevance_scores:
            # Compute rank correlation using numpy (no scipy dependency)
            correlation = self._spearman_correlation(similarities, relevance_scores)
            
            results["correlation"] = correlation
            results["aligned"] = abs(correlation) > 0.5
        
        return results
    
    def _spearman_correlation(self, x: List[float], y: List[float]) -> float:
        """Compute Spearman rank correlation using numpy."""
        x_arr = np.array(x)
        y_arr = np.array(y)
        
        # Compute ranks
        x_ranks = np.argsort(np.argsort(x_arr)).astype(float)
        y_ranks = np.argsort(np.argsort(y_arr)).astype(float)
        
        # Compute Pearson correlation of ranks
        n = len(x_ranks)
        if n == 0:
            return 0.0
        
        x_mean = np.mean(x_ranks)
        y_mean = np.mean(y_ranks)
        
        numerator = np.sum((x_ranks - x_mean) * (y_ranks - y_mean))
        denominator = np.sqrt(np.sum((x_ranks - x_mean)**2) * np.sum((y_ranks - y_mean)**2))
        
        if denominator == 0:
            return 0.0
        
        return float(numerator / denominator)
    
    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity."""
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(v1, v2) / (norm1 * norm2))


class RetrievalQualityTracker:
    """
    Track retrieval quality metrics over time.
    
    Monitors:
    - Search result relevance
    - Response quality
    - User feedback integration
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.search_history: deque = deque(maxlen=10000)
    
    def log_search(
        self,
        query: str,
        results: List[Dict[str, Any]],
        scores: List[float],
        response_time: float,
        user_feedback: Optional[int] = None  # 1-5 rating
    ):
        """Log a search event for quality tracking."""
        self.search_history.append({
            "timestamp": datetime.now(),
            "query": query,
            "result_count": len(results),
            "top_score": max(scores) if scores else 0,
            "avg_score": np.mean(scores) if scores else 0,
            "response_time": response_time,
            "user_feedback": user_feedback
        })
    
    def get_quality_metrics(
        self,
        time_window: Optional[timedelta] = None
    ) -> Dict[str, Any]:
        """Get aggregated quality metrics."""
        if not self.search_history:
            return {"error": "No search history"}
        
        history = list(self.search_history)
        
        if time_window:
            cutoff = datetime.now() - time_window
            history = [h for h in history if h["timestamp"] > cutoff]
        
        if not history:
            return {"error": "No data in time window"}
        
        # Aggregate metrics
        avg_top_score = np.mean([h["top_score"] for h in history])
        avg_response_time = np.mean([h["response_time"] for h in history])
        
        feedback_scores = [h["user_feedback"] for h in history if h["user_feedback"]]
        avg_feedback = np.mean(feedback_scores) if feedback_scores else None
        
        zero_results = sum(1 for h in history if h["result_count"] == 0)
        
        return {
            "total_searches": len(history),
            "avg_top_score": float(avg_top_score),
            "avg_response_time": float(avg_response_time),
            "avg_user_feedback": float(avg_feedback) if avg_feedback else None,
            "zero_result_rate": zero_results / len(history),
            "time_range": {
                "start": history[0]["timestamp"].isoformat(),
                "end": history[-1]["timestamp"].isoformat()
            }
        }


# Factory function for easy setup
def create_quality_monitor(
    expected_dimension: int = 384,
    enable_alerts: bool = True
) -> EmbeddingQualityMonitor:
    """Create a configured quality monitor."""
    monitor = EmbeddingQualityMonitor(
        expected_dimension=expected_dimension,
        norm_range=(0.5, 50.0),
        max_sparsity=0.5,
        window_size=1000,
        alert_threshold=0.1 if enable_alerts else 1.0
    )
    return monitor
