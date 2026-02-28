"""
KubeFlow Pipelines v2 — Evaluation & comparison component.

Compares metrics from v1 and v2, decides promotion policy,
and outputs a recommendation for traffic routing.
"""

from kfp import dsl
from kfp.dsl import Metrics, Input, ClassificationMetrics


@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["scikit-learn==1.4.2", "numpy==1.26.4"],
)
def compare_models(
    metrics_v1: Input[Metrics],
    metrics_v2: Input[Metrics],
    accuracy_threshold: float,
    comparison_output: dsl.Output[Metrics],
) -> str:
    """
    Compare model v1 and v2 metrics.

    Returns
    -------
    str : "promote_v2" | "keep_v1" | "gradual_rollout"
    """
    acc_v1 = metrics_v1.metadata.get("accuracy", 0.0)
    acc_v2 = metrics_v2.metadata.get("accuracy", 0.0)
    conf_v1 = metrics_v1.metadata.get("avg_confidence", 0.0)
    conf_v2 = metrics_v2.metadata.get("avg_confidence", 0.0)

    delta = acc_v2 - acc_v1

    print(f"Model v1: accuracy={acc_v1:.4f}, confidence={conf_v1:.4f}")
    print(f"Model v2: accuracy={acc_v2:.4f}, confidence={conf_v2:.4f}")
    print(f"Delta:    {delta:+.4f} (threshold: {accuracy_threshold})")

    # Log comparison metrics
    comparison_output.log_metric("v1_accuracy", acc_v1)
    comparison_output.log_metric("v2_accuracy", acc_v2)
    comparison_output.log_metric("accuracy_delta", delta)

    # Promotion decision
    if delta >= accuracy_threshold:
        decision = "promote_v2"
        recommendation = "v2 significantly outperforms v1 — promote to full traffic"
    elif delta >= 0:
        decision = "gradual_rollout"
        recommendation = "v2 slightly better — continue gradual A/B rollout"
    else:
        decision = "keep_v1"
        recommendation = "v2 underperforms — keep v1 as primary"

    print(f"\nDecision: {decision}")
    print(f"Recommendation: {recommendation}")
    comparison_output.log_metric("decision", decision)

    return decision
