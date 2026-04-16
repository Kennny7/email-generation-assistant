"""
Evaluation orchestrator for comparing multiple email generation strategies.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd

from src.config import (
    TEST_SCENARIOS_PATH,
    HUMAN_REFERENCE_EMAILS_PATH,
    MODEL_A_OUTPUT_PATH,
    MODEL_B_OUTPUT_PATH,
    OUTPUT_DIR,
    MODEL_A_CONFIG,
    JUDGE_PROVIDER,
    JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    JUDGE_MAX_TOKENS,
)
from src.utils.file_handler import load_json, save_csv
from src.utils.llm_client import get_llm_client, BaseLLMClient
from src.evaluation.metrics import (
    FactInclusionRate,
    ToneAlignmentScore,
    StructuralFluencyIndex,
    BaseMetric,
)
from src.logger import get_logger

logger = get_logger(__name__)


class EvaluationError(Exception):
    """Custom exception for evaluation failures."""
    pass


class EmailEvaluator:
    """
    Evaluates generated emails using custom metrics and produces comparison reports.
    """

    def __init__(
        self,
        scenarios_path: Path = TEST_SCENARIOS_PATH,
        human_reference_path: Optional[Path] = HUMAN_REFERENCE_EMAILS_PATH,
        output_dir: Path = OUTPUT_DIR,
    ):
        """
        Initialize the evaluator.

        Args:
            scenarios_path: Path to test scenarios JSON.
            human_reference_path: Path to human reference emails JSON (optional).
            output_dir: Directory for saving evaluation results.
        """
        self.scenarios_path = scenarios_path
        self.human_reference_path = human_reference_path
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True)

        self.scenarios: List[Dict[str, Any]] = []
        self.human_references: Dict[str, Dict[str, str]] = {}

        self._load_data()

    def _load_data(self) -> None:
        """Load test scenarios and human reference emails."""
        logger.info(f"Loading test scenarios from {self.scenarios_path}")
        self.scenarios = load_json(self.scenarios_path)

        if self.human_reference_path and self.human_reference_path.exists():
            logger.info(f"Loading human references from {self.human_reference_path}")
            self.human_references = load_json(self.human_reference_path)
        else:
            logger.warning("Human reference emails not found; skipping.")

    def _prepare_reference_dicts(self) -> List[Dict[str, Any]]:
        """
        Create a list of reference dicts matching scenario order.
        Each dict contains 'facts', 'tone', and optionally 'human_email'.
        """
        references = []
        for scenario in self.scenarios:
            ref = {
                "facts": scenario.get("facts", []),
                "tone": scenario.get("tone", ""),
            }
            scenario_id = scenario.get("id")
            if scenario_id in self.human_references:
                ref["human_email"] = self.human_references[scenario_id]
            references.append(ref)
        return references

    def evaluate_model(
        self,
        model_name: str,
        generated_emails: List[str],
        metrics: List[BaseMetric],
        references: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Compute all metrics for a single model's generated emails.

        Args:
            model_name: Identifier for the model/strategy.
            generated_emails: List of generated email strings.
            metrics: List of metric instances.
            references: List of reference dicts (same length as emails).

        Returns:
            DataFrame with columns: scenario_id, model, metric1, metric2, ...
        """
        if len(generated_emails) != len(self.scenarios):
            raise EvaluationError(
                f"Number of generated emails ({len(generated_emails)}) "
                f"does not match scenarios ({len(self.scenarios)})"
            )

        rows = []
        for idx, (email, ref) in enumerate(zip(generated_emails, references)):
            scenario_id = self.scenarios[idx]["id"]
            row = {
                "scenario_id": scenario_id,
                "model": model_name,
            }
            for metric in metrics:
                try:
                    score = metric.compute(email, ref)
                    row[metric.name] = round(score, 4)
                except Exception as e:
                    logger.error(f"Metric {metric.name} failed for scenario {scenario_id}: {e}")
                    row[metric.name] = None
            rows.append(row)

        return pd.DataFrame(rows)

    def run_full_evaluation(
        self,
        model_a_emails_path: Path = MODEL_A_OUTPUT_PATH,
        model_b_emails_path: Path = MODEL_B_OUTPUT_PATH,
    ) -> pd.DataFrame:
        """
        Run evaluation on both models and return combined results.

        Args:
            model_a_emails_path: Path to Model A generated emails JSON.
            model_b_emails_path: Path to Model B generated emails JSON.

        Returns:
            Combined DataFrame with all evaluation results.
        """
        logger.info("Starting full evaluation pipeline")

        # Load generated emails
        logger.info(f"Loading Model A emails from {model_a_emails_path}")
        emails_a = load_json(model_a_emails_path)

        logger.info(f"Loading Model B emails from {model_b_emails_path}")
        emails_b = load_json(model_b_emails_path)

        # Prepare references
        references = self._prepare_reference_dicts()

        # Initialize metrics
        # For ToneAlignmentScore we need an LLM client (use same provider as Model A or a dedicated one)
        llm_client = self._create_judge_llm_client()

        metrics = [
            FactInclusionRate(threshold=80.0),
            ToneAlignmentScore(llm_client),
            StructuralFluencyIndex(),
        ]

        logger.info(f"Evaluating Model A...")
        df_a = self.evaluate_model("Model A (Few-Shot CoT)", emails_a, metrics, references)

        logger.info(f"Evaluating Model B...")
        df_b = self.evaluate_model("Model B (Role-Playing)", emails_b, metrics, references)

        # Combine results
        combined_df = pd.concat([df_a, df_b], ignore_index=True)

        # Save to CSV
        output_path = self.output_dir / "evaluation_results.csv"
        logger.info(f"Saving evaluation results to {output_path}")
        combined_df.to_csv(output_path, index=False)

        # Print summary statistics
        self._print_summary(combined_df)

        return combined_df

    def _create_judge_llm_client(self) -> BaseLLMClient:
        """Create an LLM client for tone judging."""
        # Use a reliable, cost-effective model for judging
        judge_config = {
            "provider": JUDGE_PROVIDER,
            "model_name": JUDGE_MODEL,
            "temperature": JUDGE_TEMPERATURE,
            "max_tokens": JUDGE_MAX_TOKENS,
        }
        try:
            client = get_llm_client(**judge_config)
            logger.info(f"LLM judge client created: {judge_config['provider']}/{judge_config['model_name']}")
            return client
        except Exception as e:
            logger.error(f"Failed to create LLM judge client: {e}")
            raise EvaluationError("Cannot create LLM client for tone evaluation") from e

    def _print_summary(self, df: pd.DataFrame) -> None:
        """Print average scores per model to console."""
        logger.info("=" * 50)
        logger.info("EVALUATION SUMMARY (Average Scores)")
        logger.info("=" * 50)

        metric_columns = [col for col in df.columns if col not in ["scenario_id", "model"]]
        summary = df.groupby("model")[metric_columns].mean().round(4)

        for model in summary.index:
            logger.info(f"\n{model}:")
            for metric in metric_columns:
                logger.info(f"  {metric}: {summary.loc[model, metric]:.4f}")

        # Overall average across all metrics per model
        logger.info("\n" + "-" * 50)
        for model in summary.index:
            overall = summary.loc[model].mean()
            logger.info(f"{model} Overall Average: {overall:.4f}")


def main():
    """Entry point for running evaluation standalone."""
    evaluator = EmailEvaluator()
    df = evaluator.run_full_evaluation()
    print("\nEvaluation complete. Results saved to outputs/evaluation_results.csv")
    return df


if __name__ == "__main__":
    main()