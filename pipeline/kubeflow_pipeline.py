"""
KubeFlow Pipelines v2 — A/B Test Pipeline

Pipeline flow:
  ┌─────────────┐   ┌─────────────┐
  │  train_v1   │   │  train_v2   │  (parallel)
  └──────┬──────┘   └──────┬──────┘
         │                 │
         └────────┬────────┘
                  │
          ┌───────▼───────┐
          │ compare_models │
          └───────┬────────┘
                  │
          decision: promote_v2 | gradual_rollout | keep_v1

Usage:
    # Compile to YAML
    python kubeflow_pipeline.py

    # Submit via KFP SDK
    python kubeflow_pipeline.py --submit --endpoint http://<kubeflow-host>/pipeline

    # Or upload ab-test-pipeline.yaml via the KubeFlow UI
"""

import argparse
import kfp
from kfp import dsl
from kfp.compiler import Compiler

# Import pipeline components
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from components.train_component import train_model
from components.evaluate_component import compare_models

PIPELINE_NAME = "iris-ab-test-pipeline"
PIPELINE_DESCRIPTION = (
    "Trains Logistic Regression (v1) and Random Forest (v2) on Iris dataset in parallel, "
    "then compares metrics and recommends a traffic routing decision."
)


@dsl.pipeline(
    name=PIPELINE_NAME,
    description=PIPELINE_DESCRIPTION,
)
def ab_test_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    accuracy_threshold: float = 0.02,  # promote v2 if >= 2% better
):
    """
    A/B model training pipeline.

    Parameters
    ----------
    test_size          : Fraction of Iris dataset held out for evaluation
    random_state       : Random seed for reproducibility
    accuracy_threshold : Minimum accuracy improvement to promote v2
    """
    # ── Parallel training ─────────────────────────────────────────────────────
    train_v1_task = train_model(
        model_version="v1",
        test_size=test_size,
        random_state=random_state,
    )
    train_v1_task.set_display_name("Train v1: Logistic Regression")
    train_v1_task.set_cpu_limit("1")
    train_v1_task.set_memory_limit("512Mi")

    train_v2_task = train_model(
        model_version="v2",
        test_size=test_size,
        random_state=random_state,
    )
    train_v2_task.set_display_name("Train v2: Random Forest")
    train_v2_task.set_cpu_limit("2")       # RF can use more cores
    train_v2_task.set_memory_limit("1Gi")

    # ── Comparison ────────────────────────────────────────────────────────────
    compare_task = compare_models(
        metrics_v1=train_v1_task.outputs["metrics_output"],
        metrics_v2=train_v2_task.outputs["metrics_output"],
        accuracy_threshold=accuracy_threshold,
    )
    compare_task.set_display_name("Compare & Recommend")
    compare_task.after(train_v1_task, train_v2_task)


def compile_pipeline(output_path: str = "ab-test-pipeline.yaml"):
    Compiler().compile(
        pipeline_func=ab_test_pipeline,
        package_path=output_path,
    )
    print(f"Pipeline compiled → {output_path}")


def submit_pipeline(endpoint: str, experiment_name: str = "ab-test-experiment"):
    client = kfp.Client(host=endpoint)

    run = client.create_run_from_pipeline_func(
        ab_test_pipeline,
        arguments={
            "test_size": 0.2,
            "random_state": 42,
            "accuracy_threshold": 0.02,
        },
        experiment_name=experiment_name,
        run_name="ab-test-run-v1-vs-v2",
    )
    print(f"Pipeline submitted. Run URL: {endpoint}/#/runs/details/{run.run_id}")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KubeFlow A/B Test Pipeline")
    parser.add_argument("--submit", action="store_true", help="Submit to KubeFlow")
    parser.add_argument("--endpoint", default="http://localhost:8080", help="KubeFlow Pipelines endpoint")
    parser.add_argument("--output", default="ab-test-pipeline.yaml", help="Output YAML path")
    args = parser.parse_args()

    compile_pipeline(args.output)

    if args.submit:
        submit_pipeline(args.endpoint)
