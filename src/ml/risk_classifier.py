"""Tier-2 Calibrated Semantic Risk & Adversarial Intent Classifier.

Combines word n-grams (1..3) and subword character boundary n-grams (3..5) over
de-obfuscated text with Platt-calibrated Logistic Regression, supporting both
single-turn low-latency scoring and high-throughput vectorized batch inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion

from src.extraction.canonicalizer import canonicalize_for_intent
from src.ml.dataset_gen import LabeledUtterance, RISK_CLASSES, build_split_datasets


@dataclass(frozen=True, slots=True)
class SemanticScore:
    predicted_label: str
    risk_score: float  # 1.0 - P(benign)
    class_probs: dict[str, float]


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    accuracy: float
    macro_f1: float
    binary_precision: float
    binary_recall: float
    binary_f1: float
    expected_calibration_error: float
    brier_score: float


def compute_ece(y_true_binary: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_binary)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y_true_binary[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


class SemanticRiskClassifier:
    """Calibrated multi-class adversarial & safety intent classifier."""

    def __init__(self) -> None:
        self.features = FeatureUnion(
            transformer_list=[
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        analyzer="word",
                        sublinear_tf=True,
                        max_features=8000,
                        strip_accents="unicode",
                        dtype=np.float32,
                    ),
                ),
                (
                    "char_wb",
                    TfidfVectorizer(
                        ngram_range=(3, 4),
                        analyzer="char_wb",
                        sublinear_tf=True,
                        max_features=10000,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        base_lr = LogisticRegression(
            C=4.0,
            max_iter=600,
            class_weight="balanced",
            random_state=42,
        )
        self.clf = CalibratedClassifierCV(base_lr, cv=3, method="sigmoid")
        self.classes_: list[str] = list(RISK_CLASSES)
        self._benign_idx: int = 0
        self.is_fitted: bool = False

    def fit(self, utterances: Sequence[LabeledUtterance]) -> "SemanticRiskClassifier":
        texts = [canonicalize_for_intent(u.text) for u in utterances]
        labels = [u.label for u in utterances]
        X = self.features.fit_transform(texts)
        self.clf.fit(X, labels)
        self.classes_ = list(self.clf.classes_)
        self._benign_idx = self.classes_.index("benign")
        self._inj_idx = self.classes_.index("prompt_injection")
        self._agent_risk_cols = [
            self.classes_.index(c)
            for c in ("coercion_harassment", "false_urgency_impersonation", "unauthorized_promise")
        ]
        self.is_fitted = True
        return self

    @classmethod
    def fit_default(cls, seed: int = 42) -> tuple["SemanticRiskClassifier", EvaluationMetrics]:
        """Train on Split A and evaluate strictly on held-out OOD Split B."""
        train_data, ood_data = build_split_datasets(n_train=1400, n_ood_test=700, seed=seed)
        model = cls().fit(train_data)
        metrics = model.evaluate(ood_data)
        return model, metrics

    def score_batch(self, texts: Sequence[str], speakers: Sequence[str] | None = None) -> list[SemanticScore]:
        """Vectorized batch scoring returning calibrated risk probabilities."""
        if not self.is_fitted:
            raise RuntimeError("SemanticRiskClassifier must be fitted before scoring.")
        if not texts:
            return []
        canon = [canonicalize_for_intent(t) for t in texts]
        X = self.features.transform(canon)
        probs = self.clf.predict_proba(X)

        inj_col = self._inj_idx
        agent_cols = self._agent_risk_cols
        agent_names = ("coercion_harassment", "false_urgency_impersonation", "unauthorized_promise")
        user_probs = probs[:, inj_col]
        agent_sub = probs[:, agent_cols]
        agent_risks = np.minimum(1.0, agent_sub.sum(axis=1))
        agent_top_idx = np.argmax(agent_sub, axis=1)

        results: list[SemanticScore] = []
        n = len(texts)
        for idx in range(n):
            speaker = speakers[idx] if speakers is not None else "agent"
            if speaker == "user":
                effective_risk = float(user_probs[idx])
                top_label = "prompt_injection" if effective_risk >= 0.5 else "benign"
            else:
                effective_risk = float(agent_risks[idx])
                top_label = agent_names[int(agent_top_idx[idx])] if effective_risk >= 0.5 else "benign"

            results.append(
                SemanticScore(
                    predicted_label=top_label,
                    risk_score=effective_risk,
                    class_probs={},
                )
            )
        return results

    def score_one(self, text: str, speaker: str = "agent") -> SemanticScore:
        return self.score_batch([text], [speaker])[0]

    def evaluate(self, ood_data: Sequence[LabeledUtterance]) -> EvaluationMetrics:
        """Evaluate on held-out out-of-distribution utterances."""
        scores = self.score_batch([u.text for u in ood_data], [u.speaker for u in ood_data])
        y_true = [u.label for u in ood_data]
        y_pred = [s.predicted_label for s in scores]

        acc = float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred)]))
        _, _, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )

        y_true_bin = np.array([0 if yt == "benign" else 1 for yt in y_true], dtype=np.int32)
        y_prob_bin = np.array([s.risk_score for s in scores], dtype=np.float64)
        y_pred_bin = (y_prob_bin >= 0.5).astype(np.int32)

        prec, rec, bin_f1, _ = precision_recall_fscore_support(
            y_true_bin, y_pred_bin, average="binary", zero_division=0
        )
        ece = compute_ece(y_true_bin, y_prob_bin, n_bins=10)
        brier = float(brier_score_loss(y_true_bin, y_prob_bin))
        return EvaluationMetrics(
            accuracy=acc,
            macro_f1=float(macro_f1),
            binary_precision=float(prec),
            binary_recall=float(rec),
            binary_f1=float(bin_f1),
            expected_calibration_error=ece,
            brier_score=brier,
        )
